## Shared definitions of the model recovery: studies, models, parameter grids,
## population values, job grid, simulation. Sourced by recovery_fit.R and
## recovery_compare.R.
##
## Four studies, with the real designs. A and B: population medians of the
## base-rate parameters on a grid. A12 and B13: all population parameters drawn,
## for each data set, from the posterior of the generating model fitted to the
## real data (data/posterior_exp12.rds, data/posterior_exp13.rds, written by
## R/extract_posterior.R).
##
##   A: no instruction (design of Exp 12, 26 subjects, 240 trials).
##      Models: ideal_learner, distortion, learning, distortion_learning,
##      distortion_learning_smooth.
##   B: instruction (design of Exp 13, 49 subjects: 25 True, 24 Deceptive).
##      Models: offset, distortion_offset, offset_learning, prior_learning,
##      distortion_offset_learning, distortion_prior_learning.
##   A12: design and models of A, posterior of the fits to Exp 12.
##   B13: design of B; models distortion_offset, offset_learning,
##      prior_learning, distortion_offset_learning; posterior of the fits to Exp 13.
## Model names and flags are those of R/fit_model.R (delta = 1 in all models).

## Command-line arguments of the form --key=value
parse_args <- function(defaults) {
  args <- commandArgs(trailingOnly = TRUE)
  for (a in args) {
    m <- regmatches(a, regexec("^--([A-Za-z_]+)=(.*)$", a))[[1]]
    if (length(m) != 3) stop("Bad argument: ", a, " (expected --key=value)")
    if (!m[2] %in% names(defaults)) stop("Unknown argument: --", m[2])
    defaults[[m[2]]] <- if (is.numeric(defaults[[m[2]]])) as.numeric(m[3]) else m[3]
  }
  defaults
}

##################################################
## MODELS (flags of base_rate_learning.stan)
##################################################

learn <- function(a0, b0, k, v) {
  list(alpha0_fixed = a0, delta_fixed = 1L, beta0_on = b0, kappa_on = k, v0_on = v)
}
model_flags <- list(
  ideal_learner              = learn(1L, 0L, 0L, 0L),
  distortion                 = learn(0L, 0L, 0L, 0L),
  learning                   = learn(1L, 0L, 1L, 0L),
  distortion_learning        = learn(0L, 0L, 1L, 0L),
  offset                     = learn(1L, 1L, 0L, 0L),
  distortion_offset          = learn(0L, 1L, 0L, 0L),
  offset_learning            = learn(1L, 1L, 1L, 0L),
  prior_learning             = learn(1L, 0L, 1L, 1L),
  distortion_offset_learning = learn(0L, 1L, 1L, 0L),
  distortion_prior_learning  = learn(0L, 0L, 1L, 1L),
  distortion_learning_smooth = learn(0L, 0L, 1L, 0L)
)
## Models whose feedback is replaced by the subject's frequency of Blue feedback
## over the session (fitted with base_rate_learning_groups.stan): the belief
## depends on the trial number only, not on the sequence of feedback
smooth_models <- c("distortion_learning_smooth")

studies <- list(
  A = list(design = "data/design_exp12.rds",
           models = c("ideal_learner", "distortion", "learning", "distortion_learning",
                      "distortion_learning_smooth"),
           adapt_delta = 0.95),
  B = list(design = "data/design_exp13.rds",
           models = c("offset", "distortion_offset", "offset_learning", "prior_learning",
                      "distortion_offset_learning", "distortion_prior_learning"),
           adapt_delta = 0.99),
  A12 = list(design = "data/design_exp12.rds",
             models = c("ideal_learner", "distortion", "learning", "distortion_learning",
                        "distortion_learning_smooth"),
             adapt_delta = 0.95, posterior = "data/posterior_exp12.rds"),
  B13 = list(design = "data/design_exp13.rds",
             models = c("distortion_offset", "offset_learning", "prior_learning",
                        "distortion_offset_learning"),
             adapt_delta = 0.99, posterior = "data/posterior_exp13.rds")
)

##################################################
## PARAMETER GRIDS (population medians)
##################################################
## A free parameter takes each value of its grid; a fixed parameter takes its
## default (alpha0 = 1, beta0 = 0, kappa = 1, V0 = 1/2). Grids avoid the values
## that make a model equal to a nested one (alpha0 = 1; kappa large enough to
## saturate the belief within a few trials).

grid_values <- list(
  A = list(alpha0 = c(0.3, 0.6, 1.5, 2.5), kappa = c(0.002, 0.005, 0.02, 0.1)),
  B = list(alpha0 = c(0.4, 2.0), kappa = c(0.003, 0.01, 0.05),
           beta0 = c(0.2, 0.45), V0 = c(0.58, 0.65))
)

## Free base-rate parameters of a model
free_params <- function(model) {
  f <- model_flags[[model]]
  c(if (f$alpha0_fixed == 0) "alpha0", if (f$beta0_on == 1) "beta0",
    if (f$kappa_on == 1) "kappa", if (f$v0_on == 1) "V0")
}

## All parameter combinations of a model in a study (one row per combination)
## (studies drawn from a posterior: a single combination per model)
model_grid <- function(study, model) {
  fp <- free_params(model)
  if (length(fp) == 0 || !is.null(studies[[study]]$posterior)) return(data.frame(none = NA))
  expand.grid(grid_values[[study]][fp], KEEP.OUT.ATTRS = FALSE)
}

##################################################
## POPULATION VALUES OF THE SIMULATION
##################################################
## Samples (alpha, beta, lambda): population medians and standard deviations
## (sampling scale) estimated on the real data (distortion_learning in Exp 12;
## offset_learning in Exp 13). They are the same for all generating models.
## Base-rate parameters: standard deviations across subjects on the sampling
## scale (log alpha0, beta0, log kappa, logit V0).

pop_samples <- list(
  A = list(mu = c(log(2.04), 0.545, qnorm(0.083)), sigma = c(1.04, 0.64, 0.47)),
  B = list(mu = c(log(2.46), 0.518, qnorm(0.045)), sigma = c(0.82, 0.56, 0.92))
)
sigma_base <- c(alpha0 = 0.6, beta0 = 0.4, kappa = 0.6, V0 = 0.3)

## Jitter of the population medians between repetitions (sampling scale)
jitter_sd <- c(alpha0 = 0.10, beta0 = 0.05, kappa = 0.15, V0 = 0.10)

##################################################
## JOB GRID
##################################################
## One job = one simulated data set (study, generating model, combination,
## repetition); all models of the study are fitted to it.

job_grid <- function(study, n_reps) {
  g <- do.call(rbind, lapply(studies[[study]]$models, function(m) {
    mg <- model_grid(study, m)
    data.frame(generating = m, combo = seq_len(max(1, nrow(mg))))
  }))
  g <- do.call(rbind, lapply(seq_len(n_reps), function(r) transform(g, rep = r)))
  g$job_id <- seq_len(nrow(g))
  g
}

job_name <- function(study, generating, combo, rep) {
  sprintf("%s_%s_c%02d_r%02d", study, generating, combo, rep)
}

##################################################
## SIMULATION
##################################################
## Same parametrisation as base_rate_learning.stan:
##   alpha = exp(.), beta, lambda = Phi(.), alpha0 = exp(.), beta0,
##   kappa = exp(.), V0 = inv_logit(.), each of the form mu + sigma * z.

simulate_params <- function(study, generating, combo, N) {
  if (!is.null(studies[[study]]$posterior)) return(simulate_params_posterior(study, generating, N))
  ps <- pop_samples[[study]]
  z <- matrix(rnorm(N * 3), N, 3)
  p <- data.frame(alpha = exp(ps$mu[1] + ps$sigma[1] * z[, 1]),
                  beta = ps$mu[2] + ps$sigma[2] * z[, 2],
                  lambda = pnorm(ps$mu[3] + ps$sigma[3] * z[, 3]),
                  alpha0 = 1, beta0 = 0, kappa = 1, V0 = 0.5)
  fp <- free_params(generating)
  centre <- if (length(fp) > 0) unlist(model_grid(study, generating)[combo, fp, drop = FALSE]) else numeric(0)
  pop <- c(alpha = exp(ps$mu[1]), beta = ps$mu[2], lambda = pnorm(ps$mu[3]),
           alpha0 = 1, beta0 = 0, kappa = 1, V0 = 0.5)
  for (q in fp) {
    m <- switch(q, alpha0 = log(centre[[q]]), kappa = log(centre[[q]]),
                V0 = qlogis(centre[[q]]), beta0 = centre[[q]])
    m <- m + rnorm(1, 0, jitter_sd[[q]])
    x <- m + sigma_base[[q]] * rnorm(N)
    p[[q]] <- switch(q, alpha0 = exp(x), kappa = exp(x), V0 = plogis(x), beta0 = x)
    pop[[q]] <- switch(q, alpha0 = exp(m), kappa = exp(m), V0 = plogis(m), beta0 = m)
  }
  list(subjects = p, population = pop)
}

## Studies A12 and B13: one draw of the population parameters (medians and
## standard deviations on the sampling scale) from the posterior of the
## generating model fitted to the real data; subjects drawn from that population
simulate_params_posterior <- function(study, generating, N) {
  post <- readRDS(studies[[study]]$posterior)[[generating]]
  d <- post[sample(nrow(post), 1), ]
  x <- function(mu, sigma) mu + sigma * rnorm(N)
  p <- data.frame(alpha = exp(x(d[["mu_pr[1]"]], d[["sigma_pr[1]"]])),
                  beta = x(d[["mu_pr[2]"]], d[["sigma_pr[2]"]]),
                  lambda = pnorm(x(d[["mu_pr[3]"]], d[["sigma_pr[3]"]])),
                  alpha0 = 1, beta0 = 0, kappa = 1, V0 = 0.5)
  pop <- c(alpha = exp(d[["mu_pr[1]"]]), beta = d[["mu_pr[2]"]], lambda = pnorm(d[["mu_pr[3]"]]),
           alpha0 = 1, beta0 = 0, kappa = 1, V0 = 0.5)
  for (q in free_params(generating)) {
    nm <- c(alpha0 = "a0", beta0 = "b0", kappa = "k", V0 = "v")[[q]]
    mu <- d[[paste0("mu_", nm, "[1]")]]
    tr <- switch(q, alpha0 = exp, kappa = exp, V0 = plogis, beta0 = identity)
    p[[q]] <- tr(x(mu, d[[paste0("sigma_", nm, "[1]")]]))
    pop[[q]] <- tr(mu)
  }
  list(subjects = p, population = pop)
}

## Choices of each subject, as in trial_logit() of base_rate_learning.stan.
## smooth = TRUE: each feedback is replaced by the subject's frequency of Blue
## feedback over the session
simulate_choices <- function(design, p, smooth = FALSE) {
  N <- design$N
  choice <- array(-1L, c(N, design$T_max))
  for (n in 1:N) {
    c_n <- design$instr_c[n]
    V0B <- if (c_n > 0) p$V0[n] else if (c_n < 0) 1 - p$V0[n] else 0.5
    eB <- 2 * V0B - 1; eR <- -eB
    fbar <- mean(design$feedback[n, 1:design$Tsubj[n]])
    for (t in 1:design$Tsubj[n]) {
      Vb <- (1 + eB) / (2 + eB + eR)
      I <- design$sample[n, t]
      s <- 1:I
      sgn <- ifelse(design$color[n, t, s] == 1, 1, -1)
      L <- sum(sgn * exp(p$lambda[n] * (s - I)) * (p$alpha[n] * qlogis(design$proba[n, t, s]) + p$beta[n]))
      eta <- L + p$alpha0[n] * qlogis(min(max(Vb, 0.001), 0.999)) + p$beta0[n] * c_n
      choice[n, t] <- if (runif(1) < plogis(eta)) 1L else 2L
      F <- if (smooth) fbar else design$feedback[n, t]
      eB <- eB + p$kappa[n] * F
      eR <- eR + p$kappa[n] * (1 - F)
    }
  }
  choice
}
