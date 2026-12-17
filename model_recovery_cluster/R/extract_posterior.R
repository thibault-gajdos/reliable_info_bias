## Draws of the population parameters of the models fitted to the real data,
## for the studies A12 and B13 (data simulated at the fitted values).
## Run on the Mac (the fits are not on the cluster), from model_recovery_cluster/:
##   Rscript R/extract_posterior.R
## Reads ../results/fits/<experiment>/<model>.rdata (written by ../R/fit_model.R).
## Writes data/posterior_exp12.rds and data/posterior_exp13.rds: for each model,
## a data frame of 1000 posterior draws of its population parameters on the
## sampling scale (mu_pr[1:3], sigma_pr[1:3], and mu_*, sigma_* of its free
## base-rate parameters: a0 = log alpha0, b0 = beta0, k = log kappa, v = logit V0).

suppressMessages({
  library(posterior)
  library(cmdstanr)
})
set.seed(20261217)
n_draws <- 1000
pars <- c("mu_pr", "sigma_pr", "mu_a0", "sigma_a0", "mu_b0", "sigma_b0",
          "mu_k", "sigma_k", "mu_v", "sigma_v")
models <- list(exp12 = c("ideal_learner", "distortion", "learning", "distortion_learning",
                         "distortion_learning_smooth"),
               exp13 = c("distortion_offset", "offset_learning", "prior_learning",
                         "distortion_offset_learning"))
for (e in names(models)) {
  out <- list()
  for (m in models[[e]]) {
    f <- file.path("..", "results", "fits", e, paste0(m, ".rdata"))
    env <- new.env(); load(f, envir = env)
    sizes <- env$fit$metadata()$stan_variable_sizes
    vars <- intersect(pars, names(sizes)[sapply(sizes, prod) > 0])
    d <- as.data.frame(as_draws_df(env$fit$draws(vars)))
    d <- d[sample(nrow(d), n_draws), setdiff(names(d), c(".chain", ".iteration", ".draw"))]
    rownames(d) <- NULL
    out[[m]] <- d
    cat(e, m, ":", paste(names(d), collapse = " "), "\n")
    rm(env); gc()
  }
  saveRDS(out, file.path("data", paste0("posterior_", e, ".rds")))
}
cat("Written: data/posterior_exp12.rds, data/posterior_exp13.rds\n")
