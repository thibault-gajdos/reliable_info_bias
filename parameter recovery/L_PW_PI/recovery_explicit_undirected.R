# ============================================================================
# PARAMETER RECOVERY: TWO-CHANNEL MODEL — EXPLICIT UNDIRECTED (EU)
# ============================================================================
# Same structure as the original script: load model/data, grid, simulate, fit, save.
# Run: Rscript recovery_explicit_undirected.R 1
# The only command-line argument is grid row k (1 to 729).
#
# Estimated parameters: alpha, beta, lambda, alpha0, beta0, delta.
# rho = 0.90 is fixed; eta is not present in this model.
# delta is in (0,1), and alpha / alpha0 are in (0,6).
#
# Configured for bty615 on Apocrita, using the existing project environment.
# The data filenames and InstructedPrior coding match the GitHub fitting script.
# Section 2 uses the group-specific posterior values supplied on 10 November 2026.
# Grid order: lower 95% credible bound, posterior mean, upper 95% credible bound.
#
# choice/color: 1=blue, 2=red.
# CorrectResponse: correct button (0/1); Manipulation_ResponseButtonOrder maps it to colour.
# feedback: 1=blue correct, 0=red correct.
# Real stimuli and feedback are held fixed; choices are simulated.
# Summary calls use the original default syntax: q5/q95 are 90% intervals.
# No 95% coverage is claimed or calculated.

rm(list = ls(all = TRUE))
setwd('/data/home/bty615/parameter_recovery/reliable_info_bias')
renv::load()

library(cmdstanr)
library(dplyr)
library(tibble)

args <- commandArgs(trailingOnly = TRUE)
k    <- as.numeric(args[1])
stopifnot(length(k) == 1, is.finite(k), k == floor(k))

# ============================================================================
# 0. LOAD MODEL
# ============================================================================
# Compile once before launching multiple array jobs using this executable.
model <- cmdstan_model(
  stan_file     = '/data/home/bty615/Apocrita_exp13_instr/20261103T132448Z-50799/learning_2channel_instr.stan',
  cpp_options   = list(stan_threads = TRUE),
  stanc_options = list("O1")
)

# ============================================================================
# 1. LOAD STIMULUS DATA FROM ACTUAL EXPERIMENT
# ============================================================================
load(file = './data/data_priorbelief_aware_exp12.rdata')

# Exp12 names the randomised button-order field differently from Exp11/13.
# Preserve the original column; create the standard name used below.
stopifnot("Manipulation_ResponseButtonOrder" %in% names(data))
stopifnot(all(c("Response", "CorrectResponse") %in% names(data)))

binary01 <- function(x, field) {
  y <- as.character(x)
  if (anyNA(y) || !all(y %in% c("0", "1"))) {
    stop(sprintf("%s must contain only 0 and 1", field))
  }
  as.integer(y)
}

data$ResponseButtonOrder <- binary01(data$Manipulation_ResponseButtonOrder,
                                      "Manipulation_ResponseButtonOrder")
data$Response <- binary01(data$Response, "Response")
data$CorrectResponse <- binary01(data$CorrectResponse, "CorrectResponse")

stopifnot(nrow(data) > 0, !anyNA(data$ParticipantPrivateID), !anyNA(data$TrialNumber))
if (anyDuplicated(data[c("ParticipantPrivateID", "TrialNumber")])) {
  stop("Duplicate participant/trial rows.")
}

data <- data %>%
  arrange(ParticipantPrivateID, TrialNumber) %>%
  mutate(
    choice = case_when(
      ResponseButtonOrder == 1 & Response == 0 ~ 2,
      ResponseButtonOrder == 1 & Response == 1 ~ 1,
      ResponseButtonOrder == 0 & Response == 0 ~ 1,
      ResponseButtonOrder == 0 & Response == 1 ~ 2,
      TRUE ~ NA_real_
    )
  ) %>%
  mutate(
    across(
      starts_with("color"),
      ~ case_when(
        . == "blue" ~ 1,
        . == "red"  ~ 2,
        TRUE ~ NA_real_
      )
    )
  ) %>%
  rowwise() %>%
  mutate(
    sample_number = sum(!is.na(c_across(starts_with("proba_"))))
  ) %>%
  ungroup() %>%
  mutate(
    feedback = case_when(
      ResponseButtonOrder == 1 & CorrectResponse == 1 ~ 1L,
      ResponseButtonOrder == 1 & CorrectResponse == 0 ~ 0L,
      ResponseButtonOrder == 0 & CorrectResponse == 0 ~ 1L,
      ResponseButtonOrder == 0 & CorrectResponse == 1 ~ 0L,
      TRUE ~ NA_integer_
    )
  )

if (any(is.na(data$choice))) {
  stop("Some choices could not be recoded.")
}

if (any(is.na(data$feedback))) {
  stop("Some feedback values could not be recoded.")
}


if (any(data$sample_number < 1)) stop("Every trial needs at least one sample.")

subjs  <- unique(data$ParticipantPrivateID)
N      <- length(subjs)
T_max  <- max(as.integer(table(data$ParticipantPrivateID)))
I      <- max(data$sample_number)

d      <- data %>% group_by(ParticipantPrivateID) %>% summarise(t_subjs = n())
Tsubj  <- as.integer(d$t_subjs[match(subjs, d$ParticipantPrivateID)])


color_arr    <- array(1L,  c(N, T_max, I))
proba_arr    <- array(0.5, c(N, T_max, I))
sample_arr   <- array(I,   c(N, T_max))
feedback_arr <- array(0L,  c(N, T_max))

for (n in seq_len(N)) {
  t_n       <- Tsubj[n]
  data_subj <- data %>% filter(ParticipantPrivateID == subjs[n])
  
  for (j in seq_len(t_n)) {
    
    feedback_arr[n, j] <- data_subj$feedback[j]
    sample_arr[n, j]   <- data_subj$sample_number[j]
    
    for (i in seq_len(data_subj$sample_number[j])) {
      color_arr[n, j, i] <- data_subj[[paste0("color_", i)]][j]
      
      p_raw <- data_subj[[paste0("proba_", i)]][j]
      
      if (!is.na(p_raw) && p_raw > 1) {
        proba_arr[n, j, i] <- p_raw / 100
      } else {
        proba_arr[n, j, i] <- p_raw
      }
    }
  }
}

for (n in seq_len(N)) {
  for (j in seq_len(Tsubj[n])) {
    stopifnot(all(color_arr[n, j, seq_len(sample_arr[n, j])] %in% c(1L, 2L)))
    stopifnot(all(proba_arr[n, j, seq_len(sample_arr[n, j])] > 0 &
                    proba_arr[n, j, seq_len(sample_arr[n, j])] < 1))
  }
}
stopifnot(all(feedback_arr %in% c(0L, 1L)))

# This group has no directional instruction in the supplied Stan model.
# Codes 3 and 4 both return the uniform-prior feedback belief.
instr <- rep(3L, N)

# ============================================================================
# 2. PARAMETER GRID
# ============================================================================
# EU: values supplied from learning_2channel_instr_aware_exp12.rdata.
# Each range: lower 95% credible bound, posterior mean, upper 95% credible bound.
# Values are used exactly as supplied; fits are not loaded by this script.
# Six independently varied parameters: 3^6 = 729 runs per group.
alpha_range  <- c(1.626441503, 2.861628438, 4.237360807)
beta_range   <- c(0.2909248127, 0.5511811578, 0.814791084)
lambda_range <- c(0.05023895845, 0.08108166766, 0.1176398655)
alpha0_range <- c(0.2507453305, 0.5530618635, 0.800487074)
beta0_range  <- c(-0.07911066093, 0.06648083934, 0.2098300618)
delta_range  <- c(0.3807447675, 0.9025804534, 0.998015833)

parameters <- expand.grid(
  alpha_idx  = seq_along(alpha_range),
  beta_idx   = seq_along(beta_range),
  lambda_idx = seq_along(lambda_range),
  alpha0_idx = seq_along(alpha0_range),
  beta0_idx  = seq_along(beta0_range),
  delta_idx  = seq_along(delta_range)
)
stopifnot(k >= 1, k <= nrow(parameters))

mu_alpha  <- alpha_range[parameters$alpha_idx[k]]
mu_beta   <- beta_range[parameters$beta_idx[k]]
mu_lambda <- lambda_range[parameters$lambda_idx[k]]
mu_alpha0 <- alpha0_range[parameters$alpha0_idx[k]]
mu_beta0  <- beta0_range[parameters$beta0_idx[k]]
mu_delta  <- delta_range[parameters$delta_idx[k]]

Phi_approx_R <- function(x) {
  plogis(0.07056 * x^3 + 1.5976 * x)
}
Phi_approx_inv_R <- function(p) {
  if (p <= 0 || p >= 1) stop("Phi_approx inverse requires 0 < p < 1.")
  uniroot(function(x) Phi_approx_R(x) - p,
          interval = c(-20, 20), tol = 1e-12)$root
}

# Convert to raw space, matching the order and transforms in Stan.
mu_pr <- c(
  Phi_approx_inv_R(mu_alpha / 6),
  mu_beta,
  Phi_approx_inv_R(mu_lambda),
  Phi_approx_inv_R(mu_alpha0 / 6),
  mu_beta0,
  Phi_approx_inv_R(mu_delta)
)
sigma_pr <- c(0.35, 0.25, 0.35, 0.35, 0.25, 0.35)

# These truths match Stan's transformed group locations mu_*.
# They are not the arithmetic means of the individual parameter values.
group_sim <- c(mu_alpha, mu_beta, mu_lambda, mu_alpha0, mu_beta0, mu_delta)
param_names <- c("alpha", "beta", "lambda", "alpha0", "beta0", "delta")

cat(sprintf("[k=%d] alpha=%.3f beta=%.3f lambda=%.4f alpha0=%.3f beta0=%.3f delta=%.3f\n",
            k, mu_alpha, mu_beta, mu_lambda, mu_alpha0, mu_beta0, mu_delta))

# ============================================================================
# 3. SIMULATE RESPONSES
# ============================================================================
# belief_V_R reproduces the beta-CDF instruction calculation in Stan.
log_sum_exp_R <- function(x) {
  m <- max(x)
  m + log(sum(exp(x - m)))
}
belief_V_R <- function(NB, NR, instr, pw) {
  a <- 1 + NB
  b <- 1 + NR
  m <- a / (a + b)
  if (instr %in% c(3L, 4L)) return(m)
  rho <- 0.90
  log_h_lo <- pw * if (instr == 1L) log1p(-rho) else log1p(rho)
  log_h_hi <- pw * if (instr == 1L) log1p(rho) else log1p(-rho)
  log_den <- log_sum_exp_R(c(
    log_h_lo + pbeta(0.5, a, b, log.p = TRUE),
    log_h_hi + pbeta(0.5, a, b, lower.tail = FALSE, log.p = TRUE)))
  log_num <- log_sum_exp_R(c(
    log_h_lo + pbeta(0.5, a + 1, b, log.p = TRUE),
    log_h_hi + pbeta(0.5, a + 1, b, lower.tail = FALSE, log.p = TRUE)))
  m * exp(log_num - log_den)
}
softmax_R <- function(x) {
  x <- pmin(pmax(x, -100), 100)
  val <- exp(x - max(x))
  val / sum(val)
}

set.seed(42 + k)

params_indiv <- matrix(NA_real_, nrow = N, ncol = 6,
                       dimnames = list(NULL, param_names))
for (n in seq_len(N)) {
  raw <- rnorm(6, 0, 1)
  params_indiv[n, 1] <- 6 * Phi_approx_R(mu_pr[1] + sigma_pr[1] * raw[1])
  params_indiv[n, 2] <- mu_pr[2] + sigma_pr[2] * raw[2]
  params_indiv[n, 3] <- Phi_approx_R(mu_pr[3] + sigma_pr[3] * raw[3])
  params_indiv[n, 4] <- 6 * Phi_approx_R(mu_pr[4] + sigma_pr[4] * raw[4])
  params_indiv[n, 5] <- mu_pr[5] + sigma_pr[5] * raw[5]
  params_indiv[n, 6] <- Phi_approx_R(mu_pr[6] + sigma_pr[6] * raw[6])
}

# Start with NB=NR=0 and pw=1. Compute belief before each choice,
# then update counts and instruction weight using that trial's feedback.
choice_sim <- array(1L, c(N, T_max))
V_B_sim <- array(NA_real_, c(N, T_max))
p_blue_sim <- array(NA_real_, c(N, T_max))
for (n in seq_len(N)) {
  alpha_n <- params_indiv[n, 1]
  beta_n <- params_indiv[n, 2]
  lambda_n <- params_indiv[n, 3]
  alpha0_n <- params_indiv[n, 4]
  beta0_n <- params_indiv[n, 5]
  delta_n <- params_indiv[n, 6]
  NB <- 0
  NR <- 0
  pw <- 1
  for (j in seq_len(Tsubj[n])) {
    V_b <- belief_V_R(NB, NR, instr[n], pw)
    V_B_sim[n, j] <- V_b
    V_b_clamped <- min(max(V_b, .001), .999)
    evidence <- c(alpha0_n * qlogis(V_b_clamped) + beta0_n, 0)
    S <- sample_arr[n, j]
    for (s in seq_len(S)) {
      c_s <- color_arr[n, j, s]
      log_odds <- alpha_n * qlogis(proba_arr[n, j, s]) + beta_n
      evidence[c_s] <- evidence[c_s] + exp(lambda_n * (s - S)) * log_odds
    }
    prob <- softmax_R(evidence)
    p_blue_sim[n, j] <- prob[1]
    choice_sim[n, j] <- sample(1:2, 1, prob = prob)
    x <- feedback_arr[n, j]
    NB <- delta_n * NB + x
    NR <- delta_n * NR + (1 - x)
    pw <- pw * delta_n
  }
}


# ============================================================================
# 4. FIT
# New result directory keeps this posterior-based grid separate from old runs.
# ============================================================================
dir.create('./results/posterior_grid_20261110/recovery_explicit_undirected', recursive = TRUE, showWarnings = FALSE)
out_file <- sprintf('./results/posterior_grid_20261110/recovery_explicit_undirected/recover_%d.rds', k)
if (file.exists(out_file)) {
  cat(sprintf("[k=%d] Output already exists — skipping.\n", k))
  quit(save = "no", status = 0)
}

# Match available cores to the allocation requested in your cluster job.
cpus <- as.integer(Sys.getenv("NSLOTS", Sys.getenv("SLURM_CPUS_PER_TASK", "4")))
stopifnot(!is.na(cpus), cpus >= 1)
parallel_chains <- min(4L, cpus)

fit <- model$sample(
  data = list(
    N         = N,
    T_max     = T_max,
    I_max     = I,
    Tsubj     = Tsubj,
    sample    = sample_arr,
    color     = color_arr,
    proba     = proba_arr,
    choice    = choice_sim,
    feedback  = feedback_arr,
    instr     = instr,
    grainsize = 5
  ),
  iter_sampling     = 3000,
  iter_warmup       = 2000,
  chains            = 4,
  parallel_chains   = parallel_chains,
  threads_per_chain = max(1L, cpus %/% parallel_chains),
  seed              = 12345 + k,
  adapt_delta       = 0.95,
  max_treedepth     = 12,
  refresh           = 500
)

# ============================================================================
# 5. SAVE
# ============================================================================
group_param_names <- c('mu_alpha', 'mu_beta', 'mu_lambda',
                       'mu_alpha0', 'mu_beta0', 'mu_delta')
group_fitted <- fit$summary(variables = group_param_names)
group_fitted <- group_fitted[match(group_param_names, group_fitted$variable), ]

indiv_vars <- unlist(lapply(seq_along(param_names), function(p) {
  paste0("params[", seq_len(N), ",", p, "]")
}))
indiv_fitted <- fit$summary(variables = indiv_vars)
indiv_fitted <- indiv_fitted[match(indiv_vars, indiv_fitted$variable), ]

indiv_sim_vec <- c(
  params_indiv[, 1],
  params_indiv[, 2],
  params_indiv[, 3],
  params_indiv[, 4],
  params_indiv[, 5],
  params_indiv[, 6]
)

# Keep truth and fitted estimates in the same explicit order.
stopifnot(!anyNA(group_fitted$variable), !anyNA(indiv_fitted$variable))
group_fitted$true <- group_sim
indiv_fitted$true <- indiv_sim_vec

# Check estimated parameters only (exclude fixed rho and generated predictions).
diag_summary <- fit$diagnostic_summary(quiet = TRUE)
param_summary <- fit$summary(variables = c("mu_pr", "sigma_pr", "param_raw"))

parameter_grid_row <- parameters[k, ] %>%
  mutate(alpha = mu_alpha, beta = mu_beta, lambda = mu_lambda,
         alpha0 = mu_alpha0, beta0 = mu_beta0, delta = mu_delta)

results <- list(
  group              = "EU",
  k                  = k,
  parameter_grid_row = parameter_grid_row,
  group_sim          = group_sim,
  group_fitted       = group_fitted,
  indiv_sim          = indiv_sim_vec,
  indiv_fitted       = indiv_fitted,
  params_indiv_sim   = params_indiv,
  choice_sim         = choice_sim,
  param_names        = param_names,
  mu_pr_sim          = mu_pr,
  sigma_pr_sim       = sigma_pr,
  subject_ids        = subjs,
  instr              = instr,
  rho_fixed          = 0.90,
  V_B_sim            = V_B_sim,
  p_blue_sim         = p_blue_sim,
  n_divergent        = sum(diag_summary$num_divergent),
  n_max_td           = sum(diag_summary$num_max_treedepth),
  max_rhat           = max(param_summary$rhat, na.rm = TRUE),
  min_ess            = min(param_summary$ess_bulk, na.rm = TRUE)
)
saveRDS(results, out_file)
cat(sprintf("[k=%d] Done. divergences=%d max_rhat=%.3f\n",
            k, results$n_divergent, results$max_rhat))
