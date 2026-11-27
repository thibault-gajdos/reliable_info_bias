library(cmdstanr)
library(loo)
group <- commandArgs(trailingOnly = TRUE)
stopifnot(length(group) == 1L, group %in% c("truthful", "deceptive"))
model_name <- "learning_2channel_instr"
group_name <- paste0("exp13_", group)
src <- new.env()
load(file.path("data", sprintf("data_priorbelief_%s_exp13.rdata", group)), envir = src)
stopifnot(is.data.frame(src$data))
d <- as.data.frame(src$data)
colors <- paste0("color_", 1:6)
probs <- paste0("proba_", 1:6)
stopifnot(all(c("ParticipantPrivateID", "TrialNumber", "ResponseButtonOrder", "Response",
                "CorrectResponse", "InstructedPrior", colors, probs) %in% names(d)),
          nrow(d) > 0, !anyNA(d$ParticipantPrivateID), !anyNA(d$TrialNumber),
          !anyDuplicated(d[c("ParticipantPrivateID","TrialNumber")]))
trial <- as.numeric(as.character(d$TrialNumber))
stopifnot(all(is.finite(trial)))
d <- d[order(d$ParticipantPrivateID, trial), ]
subjs <- unique(d$ParticipantPrivateID)
rows <- lapply(subjs, function(id) which(d$ParticipantPrivateID == id))
N <- length(subjs)
Tsubj <- lengths(rows)
T_max <- max(Tsubj)
I_max <- 6L
binary <- function(x) {
  x <- as.character(x)
  stopifnot(all(x %in% c("0", "1")))
  as.integer(x)
}
button <- binary(d$ResponseButtonOrder)
y <- ifelse(binary(d$Response) == button, 1L, 2L)
fb <- as.integer(binary(d$CorrectResponse) == button)
col <- matrix(match(as.matrix(d[colors]), c("blue", "red")), nrow(d), 6)
p <- as.matrix(d[probs])
storage.mode(p) <- "double"
p <- p / 100
stopifnot(!anyNA(col), all(p %in% c(.50,.55,.65)))
instructed <- as.character(d$InstructedPrior)
stopifnot(all(instructed %in% c("1", "2")))
instr <- vapply(rows, function(ix) {
  code <- unique(instructed[ix])
  stopifnot(length(code) == 1)
  as.integer(code)
}, integer(1))
choice <- sample <- matrix(-1L, N, T_max)
feedback <- matrix(0L, N, T_max)
color <- array(-1L, c(N,T_max,I_max))
proba <- array(-1, c(N,T_max,I_max))
for (n in seq_along(rows)) {
  ix <- rows[[n]]
  ts <- seq_along(ix)
  choice[n,ts] <- y[ix]
  feedback[n,ts] <- fb[ix]
  sample[n,ts] <- I_max
  color[n,ts,] <- col[ix,,drop=FALSE]
  proba[n,ts,] <- p[ix,,drop=FALSE]
}
data_list <- list(N=N, T_max=T_max, I_max=I_max, Tsubj=Tsubj, color=color,
                  proba=proba, choice=choice, sample=sample, feedback=feedback,
                  instr=instr, grainsize=5L)
cat(group_name, "participants:", N, "trials:", sum(Tsubj), "instruction counts:\n")
print(table(instr))
fit_dir <- file.path("results","fits",group_name)
loo_dir <- file.path("results","loo",group_name)
dir.create(fit_dir, recursive=TRUE)
dir.create(loo_dir, recursive=TRUE)
# Each task compiles its own executable, avoiding simultaneous writes.
stan_file <- file.path(fit_dir, paste0(model_name, ".stan"))
stopifnot(file.copy(paste0(model_name, ".stan"), stan_file))
model <- cmdstan_model(stan_file, cpp_options=list(stan_threads=TRUE),
                       stanc_options=list("O1"), compile_model_methods=TRUE)
fit <- model$sample(data=data_list, seed=4321, chains=4, parallel_chains=4,
                    threads_per_chain=5, iter_warmup=2000, iter_sampling=1000,
                    max_treedepth=12, adapt_delta=.9, save_warmup=FALSE,
                    output_dir=fit_dir)
stopifnot(all(fit$return_codes() == 0L))
invisible(fit$draws())
save(fit, subjs, data_list, file=file.path(fit_dir, paste0(model_name,".rdata")))
print(fit$diagnostic_summary())
print(fit$summary(variables=c("mu_alpha","mu_beta","mu_lambda","mu_alpha0","mu_beta0","mu_delta")))
loo_result <- fit$loo(cores=10, moment_match=TRUE)
save(loo_result, file=file.path(loo_dir, paste0(model_name,".rdata")))
print(loo_result)
