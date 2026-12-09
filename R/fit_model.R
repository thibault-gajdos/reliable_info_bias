## Fit one model to one experiment.
## Run from the project root:
##   Rscript R/fit_model.R <experiment> <model> [adapt_delta]
## <experiment>: exp11 (Unaware and Aware subjects together), exp12, exp13
##   (True and Deceptive subjects together).
## <model>:
##   no_bias               samples only
##   constant_bias         samples + constant bias K towards the reference colour
##   ideal_learner         samples + logit(V_B), with alpha0 = 1 and delta = 1
##   learning              samples + alpha0 * logit(V_B)
##   learning_instruction  samples + alpha0 * logit(V_B) + beta0 * c (exp13 only)
##   learning_no_decay     as learning_instruction in exp13 and as learning
##                         otherwise, with delta = 1
##   learning_conservative as learning_no_decay, with each feedback weighted by
##                         kappa in the belief update (conservatism)
##   learning_full         alpha0, delta and kappa free; in exp13, beta0 and the
##                         prior mean V0 of the instructed colour (prior of
##                         strength 2) also free
## Models by channel: distortion (alpha0, and beta0 in exp13), instruction (V0,
## exp13 only), learning (delta and kappa). A channel that is off takes its
## default: alpha0 = 1 and beta0 = 0; V0 = 1/2; delta = kappa = 1.
##   ideal_learner           no channel
##   learning_no_decay       distortion only
##   learning_only           learning only
##   learning_only_no_decay  learning only, with delta = 1 (kappa alone)
##   instruction_only        instruction only (exp13 only)
##   distortion_instruction  distortion + instruction (exp13 only)
##   distortion_learning     distortion + learning
##   instruction_learning    instruction + learning (exp13 only)
##   learning_full           all three channels
## Same, with delta = 1 (kappa alone in the learning channel):
##   instruction_learning_no_decay  instruction + learning (exp13 only)
##   learning_full_no_decay         all three channels (exp13 only; in exp11 and
##                                  exp12 it is learning_conservative)
## adapt_delta: target acceptance rate of the sampler (default 0.9).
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

##################################################
## MODELS
##################################################

## Stan file and flags of each model. In learning_no_decay,
## learning_conservative and learning_full, beta0 is estimated in exp13 only.
## In learning_full, V0 is estimated in exp13 only (V0 = 1/2 without instruction).
models <- list(
  no_bias              = list(stan = "constant_bias", bias_on = 0),
  constant_bias        = list(stan = "constant_bias", bias_on = 1),
  ideal_learner        = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 1, beta0_on = 0,
                              kappa_on = 0, v0_on = 0),
  learning             = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 0, beta0_on = 0,
                              kappa_on = 0, v0_on = 0),
  learning_instruction = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 0, beta0_on = 1,
                              kappa_on = 0, v0_on = 0),
  learning_no_decay    = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 1,
                              beta0_on = as.integer(experiment == "exp13"), kappa_on = 0, v0_on = 0),
  learning_conservative = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 1,
                               beta0_on = as.integer(experiment == "exp13"), kappa_on = 1, v0_on = 0),
  learning_full        = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 0,
                              beta0_on = as.integer(experiment == "exp13"), kappa_on = 1,
                              v0_on = as.integer(experiment == "exp13")),
  learning_only        = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 0, beta0_on = 0,
                              kappa_on = 1, v0_on = 0),
  learning_only_no_decay = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 1, beta0_on = 0,
                                kappa_on = 1, v0_on = 0),
  instruction_only     = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 1, beta0_on = 0,
                              kappa_on = 0, v0_on = 1),
  distortion_instruction = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 1, beta0_on = 1,
                                kappa_on = 0, v0_on = 1),
  distortion_learning  = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 0,
                              beta0_on = as.integer(experiment == "exp13"), kappa_on = 1, v0_on = 0),
  instruction_learning = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 0, beta0_on = 0,
                              kappa_on = 1, v0_on = 1),
  instruction_learning_no_decay = list(stan = "base_rate_learning", alpha0_fixed = 1, delta_fixed = 1,
                                       beta0_on = 0, kappa_on = 1, v0_on = 1),
  learning_full_no_decay = list(stan = "base_rate_learning", alpha0_fixed = 0, delta_fixed = 1,
                                beta0_on = 1, kappa_on = 1, v0_on = 1)
)
stopifnot(experiment %in% c("exp11", "exp12", "exp13"), model %in% names(models))
model_info <- models[[model]]
exp13_only <- c("learning_instruction", "instruction_only", "distortion_instruction", "instruction_learning",
                "instruction_learning_no_decay", "learning_full_no_decay")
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
data_list <- c(data_list, model_info[setdiff(names(model_info), "stan")])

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
  iter_warmup = 2000,
  iter_sampling = 1000,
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
invisible(fit$draws())  # load the draws before saving
save(fit, subjs, data_list, subj_info, model_info,
     file = file.path(fit_dir, paste0(model, ".rdata")))
cat("Saved", file.path(fit_dir, paste0(model, ".rdata")), "\n")

loo_result <- fit$loo(cores = n_cores, moment_match = TRUE)
print(loo_result)
save(loo_result, file = file.path(loo_dir, paste0(model, ".rdata")))
cat("Saved", file.path(loo_dir, paste0(model, ".rdata")), "\n")
