## Fit one model to one experiment.
## Run from the project root:
##   Rscript R/fit_model.R <experiment> <model> [adapt_delta] [iter_sampling] [iter_warmup]
## <experiment>: exp11 (Unaware and Aware subjects together), exp12, exp13
##   (True and Deceptive subjects together).
## <model>: the name lists the channels that are on, in a fixed order.
##   Distortion: alpha0. Instruction (exp13 only), in one of two forms:
##   offset (beta0 * c) or prior (V0). Learning: kappa. Forgetting: delta.
##   A channel that is off takes its default: alpha0 = 1; beta0 = 0; V0 = 1/2;
##   kappa = 1; delta = 1.
##   no_bias                      samples only
##   constant_bias                samples + constant bias K towards the
##                                reference colour
##   ideal_learner                samples + logit(V_B), no channel
##   distortion                   distortion
##   learning                     learning
##   distortion_learning          distortion + learning
## Exp13 only:
##   offset, prior                instruction
##   distortion_offset, distortion_prior
##   offset_learning, prior_learning
##   distortion_offset_learning, distortion_prior_learning
## Controls, with forgetting added to the best models:
##   distortion_learning_forgetting
##   distortion_offset_learning_forgetting  (exp13 only)
## Checks, with stan/base_rate_learning_groups.stan:
##   distortion_learning_smooth, offset_learning_smooth, prior_learning_smooth
##     each feedback replaced by the subject's frequency of Blue feedback over
##     the session: the belief depends on the trial number only (offset_ and
##     prior_ in exp13 only)
##   distortion_learning_labels  one population mean per label (Unaware, Aware)
##     for alpha, alpha0, kappa (exp11 only)
##   offset_learning_labels      one population mean per label (True, Deceptive)
##     for alpha, beta0, kappa (exp13 only)
## adapt_delta: target acceptance rate of the sampler (default 0.9).
## iter_sampling, iter_warmup: iterations per chain (defaults 1000 and 2000).
## Outputs: results/fits/<experiment>/<model>.rdata (fit, subjs, data_list,
##   subj_info, model_info) and results/loo/<experiment>/<model>.rdata.

library(tidyverse)
library(posterior)
library(cmdstanr)
library(loo)

stopifnot(dir.exists("stan"), dir.exists("data"))  # must run from the project root

args <- commandArgs(trailingOnly = TRUE)
experiment  <- if (length(args) >= 1) args[1] else "exp13"
model       <- if (length(args) >= 2) args[2] else "constant_bias"
adapt_delta <- if (length(args) >= 3) as.numeric(args[3]) else 0.9
iter_sampling <- if (length(args) >= 4) as.integer(args[4]) else 1000
iter_warmup   <- if (length(args) >= 5) as.integer(args[5]) else 2000

##################################################
## MODELS
##################################################

## Stan file and flags of each model.
learn <- function(a0, d, b0, k, v) {
  list(stan = "base_rate_learning", alpha0_fixed = a0, delta_fixed = d, beta0_on = b0,
       kappa_on = k, v0_on = v)
}
## Models of stan/base_rate_learning_groups.stan: smooth = 1 replaces the
## feedback by its frequency; labels: parameters with one mean per label
check <- function(a0, d, b0, k, v, smooth = 0, labels = c()) {
  c(learn(a0, d, b0, k, v)[-1],
    list(stan = "base_rate_learning_groups", smooth = smooth,
         lab_alpha = as.integer("alpha" %in% labels), lab_alpha0 = as.integer("alpha0" %in% labels),
         lab_beta0 = as.integer("beta0" %in% labels), lab_kappa = as.integer("kappa" %in% labels)))
}
models <- list(
  no_bias                    = list(stan = "constant_bias", bias_on = 0),
  constant_bias              = list(stan = "constant_bias", bias_on = 1),
  #                                 alpha0_fixed, delta_fixed, beta0_on, kappa_on, v0_on
  ideal_learner              = learn(1, 1, 0, 0, 0),
  distortion                 = learn(0, 1, 0, 0, 0),
  learning                   = learn(1, 1, 0, 1, 0),
  distortion_learning        = learn(0, 1, 0, 1, 0),
  offset                     = learn(1, 1, 1, 0, 0),
  prior                      = learn(1, 1, 0, 0, 1),
  distortion_offset          = learn(0, 1, 1, 0, 0),
  distortion_prior           = learn(0, 1, 0, 0, 1),
  offset_learning            = learn(1, 1, 1, 1, 0),
  prior_learning             = learn(1, 1, 0, 1, 1),
  distortion_offset_learning = learn(0, 1, 1, 1, 0),
  distortion_prior_learning  = learn(0, 1, 0, 1, 1),
  distortion_learning_forgetting        = learn(0, 0, 0, 1, 0),
  distortion_offset_learning_forgetting = learn(0, 0, 1, 1, 0),
  distortion_learning_smooth = check(0, 1, 0, 1, 0, smooth = 1),
  offset_learning_smooth     = check(1, 1, 1, 1, 0, smooth = 1),
  prior_learning_smooth      = check(1, 1, 0, 1, 1, smooth = 1),
  distortion_learning_labels = check(0, 1, 0, 1, 0, labels = c("alpha", "alpha0", "kappa")),
  offset_learning_labels     = check(1, 1, 1, 1, 0, labels = c("alpha", "beta0", "kappa"))
)
stopifnot(experiment %in% c("exp11", "exp12", "exp13"), model %in% names(models))
model_info <- models[[model]]
exp13_only <- grep("offset|prior", names(models), value = TRUE)
if (model == "distortion_learning_labels" && experiment != "exp11") {
  stop(model, " needs two labels without instruction: exp11 only.")
}
if (model %in% exp13_only && experiment != "exp13") {
  stop(model, " needs an instruction: exp13 only.")
}

##################################################
## LOAD THE DATA
##################################################

## Each data file is one group of subjects; `group` is the group used by the
## model (one mean of K per group), `label` describes the subjects.
load_data <- function(f) { e <- new.env(); load(f, envir = e); e$data }
files <- switch(experiment,
  exp11 = tibble(file = c("data/data_priorbelief_unaware_exp11.rdata",
                          "data/data_priorbelief_aware_exp11.rdata"),
                 group = c("Exp11", "Exp11"), label = c("Unaware", "Aware")),
  exp12 = tibble(file = "data/data_priorbelief_aware_exp12.rdata",
                 group = "Exp12", label = "Undirected"),
  exp13 = tibble(file = c("data/data_priorbelief_truthful_exp13.rdata",
                          "data/data_priorbelief_deceptive_exp13.rdata"),
                 group = c("True", "Deceptive"), label = c("True", "Deceptive"))
)
data <- map_dfr(seq_len(nrow(files)), function(j) {
  d <- load_data(files$file[j])
  if (!"ResponseButtonOrder" %in% names(d)) {
    d <- d %>% rename(ResponseButtonOrder = Manipulation_ResponseButtonOrder)
  }
  if (!"InstructedPrior" %in% names(d)) d$InstructedPrior <- NA_integer_
  d %>% select(ParticipantPrivateID, ResponseButtonOrder, Response, CorrectResponse,
               TrialNumber, Prior_Belief, InstructedPrior,
               starts_with("proba_"), starts_with("color_")) %>%
    mutate(group = files$group[j], label = files$label[j])
})

## Choice: 1 = Blue, 2 = Red. Feedback: 1 = Blue correct, 0 = Red correct.
## ResponseButtonOrder = 1: Response 1 is Blue; ResponseButtonOrder = 0: Response 0 is Blue.
data <- data %>%
  mutate(
    choice = case_when(
      ResponseButtonOrder == 1 & Response == 1 ~ 1L,
      ResponseButtonOrder == 1 & Response == 0 ~ 2L,
      ResponseButtonOrder == 0 & Response == 0 ~ 1L,
      ResponseButtonOrder == 0 & Response == 1 ~ 2L
    ),
    feedback = case_when(
      ResponseButtonOrder == 1 & CorrectResponse == 1 ~ 1L,
      ResponseButtonOrder == 1 & CorrectResponse == 0 ~ 0L,
      ResponseButtonOrder == 0 & CorrectResponse == 0 ~ 1L,
      ResponseButtonOrder == 0 & CorrectResponse == 1 ~ 0L
    ),
    across(starts_with("color_"), ~ case_when(. == "blue" ~ 1L, . == "red" ~ 2L))
  )
data$sample_number <- rowSums(!is.na(select(data, starts_with("proba_"))))

##################################################
## SUBJECTS
##################################################

## Reference colour (1 = Blue, 2 = Red): the instructed colour in exp13, the
## majority colour of the feedback (Prior_Belief) otherwise.
## instr_c: +1 instructed Blue, -1 instructed Red, 0 without instruction.
subj_info <- data %>%
  group_by(ParticipantPrivateID) %>%
  summarise(group = first(group), label = first(label), T = n(),
            majority = first(Prior_Belief), instructed = first(InstructedPrior),
            freq_blue = mean(feedback), .groups = "drop") %>%
  mutate(ref = if (experiment == "exp13") instructed else majority,
         instr_c = if (experiment == "exp13") ifelse(instructed == 1, 1L, -1L) else 0L,
         grp = match(group, unique(files$group)))
stopifnot(
  all(subj_info$majority %in% 1:2),
  all(ifelse(subj_info$majority == 1, subj_info$freq_blue > 0.5, subj_info$freq_blue < 0.5)),
  all(subj_info$ref %in% 1:2)
)
subjs <- subj_info$ParticipantPrivateID
N <- length(subjs)
T_max <- max(subj_info$T)
I_max <- max(data$sample_number)
cat("Experiment", experiment, "- model", model, "- N =", N, "\n")
print(count(subj_info, group, label))

##################################################
## ARRAYS FOR STAN
##################################################

choice   <- array(-1L, c(N, T_max))
feedback <- array(0L, c(N, T_max))
sample   <- array(-1L, c(N, T_max))
color    <- array(-1L, c(N, T_max, I_max))
proba    <- array(-1, c(N, T_max, I_max))
for (n in 1:N) {
  d <- data %>% filter(ParticipantPrivateID == subjs[n]) %>% arrange(TrialNumber)
  t <- nrow(d)
  choice[n, 1:t] <- d$choice
  feedback[n, 1:t] <- d$feedback
  sample[n, 1:t] <- d$sample_number
  for (k in 1:t) {
    for (i in 1:d$sample_number[k]) {
      color[n, k, i] <- d[[paste0("color_", i)]][k]
      proba[n, k, i] <- d[[paste0("proba_", i)]][k] / 100
    }
  }
}
stopifnot(
  !anyNA(data$choice), !anyNA(data$feedback), all(data$sample_number >= 1),
  all(color[color != -1] %in% 1:2),
  all(proba[proba != -1] > 0 & proba[proba != -1] < 1)
)

data_list <- list(
  N = N, T_max = T_max, I_max = I_max, Tsubj = subj_info$T,
  sample = sample, color = color, proba = proba, choice = choice,
  feedback = feedback, instr_c = subj_info$instr_c, ref = subj_info$ref,
  G = length(unique(files$group)), grp = subj_info$grp,
  grainsize = 5
)
data_list <- c(data_list, model_info[setdiff(names(model_info), c("stan", "smooth"))])
## Models of base_rate_learning_groups.stan: labels, and smoothed feedback
if (model_info$stan == "base_rate_learning_groups") {
  data_list$L <- length(unique(subj_info$label))
  data_list$lab <- match(subj_info$label, unique(files$label))
  if (model_info$smooth == 1) {
    for (n in 1:N) data_list$feedback[n, 1:subj_info$T[n]] <- subj_info$freq_blue[n]
  }
}

##################################################
## FIT
##################################################

n_cores <- parallel::detectCores()
stan_model <- cmdstan_model(
  stan_file = file.path("stan", paste0(model_info$stan, ".stan")),
  cpp_options = list(stan_opencl = FALSE, stan_threads = TRUE),
  stanc_options = list("O1"),
  compile_model_methods = TRUE,  # needed by the moment matching of loo
  force_recompile = TRUE         # model methods are only available after a compilation
)
fit <- stan_model$sample(
  data = data_list,
  seed = 4321,
  chains = 4,
  parallel_chains = 4,
  threads_per_chain = max(1, floor(n_cores / 4)),
  iter_warmup = iter_warmup,
  iter_sampling = iter_sampling,
  max_treedepth = 12,
  adapt_delta = adapt_delta
)

##################################################
## SAVE THE FIT, THEN LOO
##################################################

fit_dir <- file.path("results/fits", experiment)
loo_dir <- file.path("results/loo", experiment)
dir.create(fit_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(loo_dir, recursive = TRUE, showWarnings = FALSE)
model_info$model <- model
model_info$experiment <- experiment
model_info$adapt_delta <- adapt_delta
model_info$iter_sampling <- iter_sampling
model_info$iter_warmup <- iter_warmup
invisible(fit$draws())  # load the draws before saving
save(fit, subjs, data_list, subj_info, model_info,
     file = file.path(fit_dir, paste0(model, ".rdata")))
cat("Saved", file.path(fit_dir, paste0(model, ".rdata")), "\n")

loo_result <- fit$loo(cores = n_cores, moment_match = TRUE)
print(loo_result)
save(loo_result, file = file.path(loo_dir, paste0(model, ".rdata")))
cat("Saved", file.path(loo_dir, paste0(model, ".rdata")), "\n")
