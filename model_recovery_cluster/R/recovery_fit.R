## Model recovery, one job: simulate one data set from one generating model,
## fit all models of the study to it, save LOO and summaries.
## Run from model_recovery_cluster/:
##   Rscript R/recovery_fit.R --study=A --job_id=1 [--n_reps=10] [--threads_per_chain=2]
## The job grid (generating model, combination, repetition) is built by
## job_grid() in recovery_setup.R; R/recovery_fit.R --study=A --list=yes prints it.
## Outputs, in results/<study>/:
##   loo/<job>_fitted-<model>.rds     PSIS-LOO object
##   summary/<job>_fitted-<model>.rds diagnostics and posterior summaries
##   truth/<job>.rds                  generating parameters (population, subjects)
## A job whose LOO files all exist is skipped. The fits themselves are not kept.

suppressMessages({
  library(cmdstanr)
  library(posterior)
  library(loo)
})
source("R/recovery_setup.R")

opt <- parse_args(list(study = "A", job_id = 1, n_reps = 10, n_chains = 4,
                       threads_per_chain = 2, iter_warmup = 1000, iter_sampling = 1000,
                       adapt_delta = NA_real_, max_treedepth = 12, list = "no",
                       stan_exe = "stan/base_rate_learning",
                       stan_exe_smooth = "stan/base_rate_learning_groups"))
study <- opt$study
stopifnot(study %in% names(studies))
S <- studies[[study]]
jobs <- job_grid(study, opt$n_reps)
if (opt$list == "yes") {
  print(jobs, row.names = FALSE)
  cat(nrow(jobs), "jobs\n")
  quit(status = 0)
}
stopifnot(opt$job_id %in% jobs$job_id)
job <- jobs[jobs$job_id == opt$job_id, ]
name <- job_name(study, job$generating, job$combo, job$rep)
adapt_delta <- if (is.na(opt$adapt_delta)) S$adapt_delta else opt$adapt_delta

out <- file.path("results", study)
for (d in c("loo", "summary", "truth")) dir.create(file.path(out, d), recursive = TRUE, showWarnings = FALSE)
loo_file <- function(m) file.path(out, "loo", paste0(name, "_fitted-", m, ".rds"))
if (all(file.exists(sapply(S$models, loo_file)))) {
  cat("All LOO files exist for", name, "- skipping.\n")
  quit(status = 0)
}

cat("Job", opt$job_id, "of", nrow(jobs), ":", name, "\n")

##################################################
## SIMULATE
##################################################

## Seeds depend only on the job identity (not on job_id), so that changing
## n_reps does not change the existing data sets
key <- match(job$generating, names(model_flags)) * 1e4 + job$combo * 100 + job$rep +
  c(A = 0, B = 5e5, A12 = 1e6, B13 = 1.5e6)[[study]]
set.seed((key * 9973) %% 2147483647)
design <- readRDS(S$design)
truth <- simulate_params(study, job$generating, job$combo, design$N)
choice <- simulate_choices(design, truth$subjects, smooth = job$generating %in% smooth_models)
saveRDS(c(truth, list(job = job, choice = choice)), file.path(out, "truth", paste0(name, ".rds")))
cat("Population values:", paste(names(truth$population), signif(truth$population, 3), sep = " = ", collapse = ", "), "\n")
cat("Choices of Blue:", round(mean(choice[choice > 0] == 1), 3), "\n")

data_base <- list(N = design$N, T_max = design$T_max, I_max = design$I_max, Tsubj = design$Tsubj,
                  sample = design$sample, color = design$color, proba = design$proba,
                  choice = choice, feedback = design$feedback, instr_c = design$instr_c,
                  ref = design$ref, G = design$G, grp = design$grp, grainsize = 5)

##################################################
## FIT ALL MODELS
##################################################

model <- cmdstan_model(exe_file = opt$stan_exe)
model_smooth <- if (any(S$models %in% smooth_models)) cmdstan_model(exe_file = opt$stan_exe_smooth)
## Data of the smooth models: feedback replaced by its frequency, one label
data_smooth <- data_base
for (n in 1:design$N) {
  data_smooth$feedback[n, 1:design$Tsubj[n]] <- mean(design$feedback[n, 1:design$Tsubj[n]])
}
data_smooth <- c(data_smooth, list(L = 1L, lab = rep(1L, design$N), lab_alpha = 0L, lab_alpha0 = 0L,
                                   lab_beta0 = 0L, lab_kappa = 0L))
tmp <- file.path(tempdir(), name)
dir.create(tmp, showWarnings = FALSE)
pars <- c("alpha", "beta", "lambda", "alpha0", "beta0", "delta", "kappa", "V0")

for (m in S$models) {
  if (file.exists(loo_file(m))) { cat("--", m, ": done, skipping\n"); next }
  cat("--", m, "\n")
  t0 <- Sys.time()
  smooth <- m %in% smooth_models
  fit <- tryCatch((if (smooth) model_smooth else model)$sample(
      data = c(if (smooth) data_smooth else data_base, model_flags[[m]]), seed = (key * 6271) %% 2147483647 + match(m, S$models),
      chains = opt$n_chains, parallel_chains = opt$n_chains,
      threads_per_chain = opt$threads_per_chain,
      iter_warmup = opt$iter_warmup, iter_sampling = opt$iter_sampling,
      adapt_delta = adapt_delta, max_treedepth = opt$max_treedepth,
      refresh = 0, show_messages = FALSE, output_dir = tmp),
    error = function(e) { cat("  fit failed:", conditionMessage(e), "\n"); NULL })
  if (is.null(fit)) next

  ## Diagnostics: R-hat and ESS of all sampled parameters
  sizes <- fit$metadata()$stan_variable_sizes
  vars <- setdiff(names(sizes)[sapply(sizes, prod) > 0],
                  c("lp__", "params", "K", "K_mean", "log_lik", "y_pred", "off",
                    grep("^mu_(alpha|beta|lambda|alpha0|beta0|delta|kappa|V0)$",
                         names(sizes), value = TRUE)))
  conv <- summarise_draws(fit$draws(vars), "rhat", "ess_bulk", "ess_tail")
  diag <- fit$diagnostic_summary(quiet = TRUE)

  ## Posterior summaries: population medians and subject parameters
  q <- function(x) c(median = median(x), q2.5 = unname(quantile(x, 0.025)), q97.5 = unname(quantile(x, 0.975)))
  pop_vars <- c("mu_alpha", "mu_beta", "mu_lambda", "mu_alpha0", "mu_beta0", "mu_kappa", "mu_V0")
  dp <- as_draws_matrix(fit$draws(pop_vars))
  pop <- t(apply(dp, 2, q))
  pop <- rbind(pop, alpha0_over_alpha = q(dp[, "mu_alpha0"] / dp[, "mu_alpha"]),
               alpha0_kappa = q(dp[, "mu_alpha0"] * dp[, "mu_kappa"]))
  P <- as_draws_matrix(fit$draws("params"))
  subj <- lapply(seq_along(pars), function(k) t(apply(P[, sprintf("params[%d,%d]", 1:design$N, k)], 2, q)))
  names(subj) <- pars
  a <- P[, sprintf("params[%d,1]", 1:design$N)]; a0 <- P[, sprintf("params[%d,4]", 1:design$N)]
  k <- P[, sprintf("params[%d,7]", 1:design$N)]
  subj$alpha0_over_alpha <- t(apply(a0 / a, 2, q))
  subj$alpha0_kappa <- t(apply(a0 * k, 2, q))

  ## LOO (PSIS, as in Ota et al. 2026)
  ll <- fit$draws("log_lik", format = "draws_array")
  loo_obj <- loo(ll, r_eff = relative_eff(exp(ll)), cores = 1)

  saveRDS(list(job = job, fitted = m, max_rhat = max(conv$rhat, na.rm = TRUE),
               min_ess_bulk = min(conv$ess_bulk, na.rm = TRUE),
               min_ess_tail = min(conv$ess_tail, na.rm = TRUE),
               divergences = sum(diag$num_divergent), treedepth = sum(diag$num_max_treedepth),
               pareto_k_bad = sum(loo_obj$diagnostics$pareto_k > 0.7),
               population = pop, subjects = subj,
               minutes = as.numeric(difftime(Sys.time(), t0, units = "mins"))),
          file.path(out, "summary", paste0(name, "_fitted-", m, ".rds")))
  saveRDS(loo_obj, loo_file(m))
  cat(sprintf("  elpd %.1f (%.1f) | max R-hat %.3f | min ESS %.0f | divergences %d | %.1f min\n",
              loo_obj$estimates["elpd_loo", 1], loo_obj$estimates["elpd_loo", 2],
              max(conv$rhat, na.rm = TRUE), min(conv$ess_bulk, na.rm = TRUE),
              sum(diag$num_divergent), as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  unlink(fit$output_files())
  rm(fit, P, dp, ll); gc(verbose = FALSE)
}
unlink(tmp, recursive = TRUE)
cat("Done.\n")
