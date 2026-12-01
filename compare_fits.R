## Compare several fits: pairs plots of all parameters, population medians
## across groups and models, and LOO comparisons within each group.
## Run from the project root:
##   Rscript compare_fits.R [group ...]
## Default groups: exp13_truthful exp13_deceptive. Every model with a fit in
## stan/results/fits/<group>/ is included.
## Outputs: stan/results/comparison/

suppressMessages({
  library(tidyverse)
  library(cmdstanr)
  library(posterior)
  library(bayesplot)
  library(loo)
})

stopifnot(dir.exists("stan"), dir.exists("data"))  # must run from the project root

args <- commandArgs(trailingOnly = TRUE)
groups <- if (length(args) >= 1) args else c("exp13_truthful", "exp13_deceptive")
out_dir <- "stan/results/comparison"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

n_plot <- 1000  # draws shown in each pairs plot (thinned, to keep the PDFs small)
short <- function(m) sub("^learning_2channel_instr_?", "", m)

fits <- map_dfr(groups, function(g) {
  f <- list.files(file.path("stan/results/fits", g), pattern = "\\.rdata$")
  tibble(group = g, model = sub("\\.rdata$", "", f))
})
stopifnot(nrow(fits) > 0)
print(fits)

##################################################
## 1. PAIRS PLOTS AND POPULATION MEDIANS, FIT BY FIT
##################################################

medians <- list()
pdf(file.path(out_dir, "pairs_group_all_fits.pdf"), width = 10, height = 10)
for (i in seq_len(nrow(fits))) {
  g <- fits$group[i]; m <- fits$model[i]
  env <- new.env()
  load(file.path("stan/results/fits", g, paste0(m, ".rdata")), envir = env)
  fit <- env$fit
  N <- env$data_list$N
  n_par <- fit$metadata()$stan_variable_sizes$params[2]
  par_names <- if (n_par == 4) c("alpha", "beta", "lambda", "beta0") else
    c("alpha", "beta", "lambda", "alpha0", "beta0", "delta")
  group_pars <- intersect(c("rho", "delta_I"), fit$metadata()$stan_variables)
  joint <- "mu_T_alpha" %in% fit$metadata()$stan_variables
  if (joint) {
    ## Joint model: medians of each group, and group differences (gamma)
    est_pars <- if (env$data_list$alpha0_zero == 1) setdiff(par_names, "alpha0") else par_names
    on <- which(env$data_list$offset_on == 1)
    vars <- c(paste0("mu_T_", est_pars), paste0("mu_D_", est_pars), sprintf("gamma_eff[%d]", on))
    pairs_vars <- c(paste0("mu_T_", est_pars), sprintf("gamma_eff[%d]", on))
    subj_k <- match(est_pars, par_names)
  } else {
    vars <- c(paste0("mu_", par_names), group_pars)
    pairs_vars <- vars
    subj_k <- seq_along(par_names)
  }
  np <- nuts_params(fit)
  n_div <- sum(np$Value[np$Parameter == "divergent__"])

  ## Group level: all population medians (and rho, delta_I when estimated)
  ## Thin within each chain; keep the matching sampler diagnostics
  n_chains <- nchains(fit$draws("lp__"))
  thin <- max(1, floor(niterations(fit$draws("lp__")) / (n_plot / n_chains)))
  draws_g <- thin_draws(fit$draws(pairs_vars), thin = thin)
  kept_it <- seq(1, niterations(fit$draws("lp__")), by = thin)
  np_g <- np %>% filter(Iteration %in% kept_it) %>%
    mutate(Iteration = match(Iteration, kept_it))
  p <- mcmc_pairs(draws_g, np = np_g,
                  off_diag_args = list(size = 0.4, alpha = 0.25))
  if (i > 1) grid::grid.newpage()
  grid::grid.draw(p)
  grid::grid.text(sprintf("%s - %s (%d draws shown; upper: chains 1-2, lower: chains 3-4; %d divergent transitions in the fit)", g, m, n_plot, n_div),
                  y = 0.995, gp = grid::gpar(fontsize = 11))

  ## Subject level: all subject parameters, one page per subject
  pd <- thin_draws(fit$draws("params"), thin = thin)
  pdf(file.path(out_dir, sprintf("pairs_subjects_%s_%s.pdf", g, m)), width = 10, height = 10)
  for (n in 1:N) {
    v <- sprintf("params[%d,%d]", n, subj_k)
    if (n > 1) grid::grid.newpage()
    grid::grid.draw(mcmc_pairs(subset_draws(pd, variable = v),
                               off_diag_args = list(size = 0.4, alpha = 0.25)))
    grid::grid.text(sprintf("%s - %s - subject %d (%s)", g, m, n, env$subjs[n]),
                    y = 0.995, gp = grid::gpar(fontsize = 10))
  }
  invisible(dev.off())  # back to the group-level PDF

  ## Population medians, plus the ratio alpha0 / alpha of the median subject
  d <- as_draws_df(fit$draws(vars))
  if (joint) {
    for (pf in c("mu_T_", "mu_D_")) if (paste0(pf, "alpha0") %in% names(d))
      d[[paste0(pf, "alpha0 / mu_alpha")]] <- d[[paste0(pf, "alpha0")]] / d[[paste0(pf, "alpha")]]
  } else if ("alpha0" %in% par_names) d$`mu_alpha0 / mu_alpha` <- d$mu_alpha0 / d$mu_alpha
  ## In the joint model, mu_T_x and mu_D_x are reported as mu_x of the groups
  ## "<group>:True" and "<group>:Deceptive"
  lab_group <- function(v) if (grepl("^mu_T_", v)) paste0(g, ":True") else if (grepl("^mu_D_", v)) paste0(g, ":Deceptive") else g
  lab_par <- function(v) sub("^mu_[TD]_", "mu_", v)
  keep_v <- setdiff(names(d), c(".chain", ".iteration", ".draw"))
  medians[[i]] <- map_dfr(keep_v, function(v) tibble(
    group = lab_group(v), model = short(m), parameter = lab_par(v),
    median = median(d[[v]]),
    q2.5 = unname(quantile(d[[v]], 0.025)),
    q97.5 = unname(quantile(d[[v]], 0.975))))

  rm(fit, env, pd, d); invisible(gc())
}
invisible(dev.off())

medians <- bind_rows(medians)
write_csv(medians, file.path(out_dir, "population_medians.csv"))

p_med <- medians %>%
  mutate(parameter = factor(parameter, levels = unique(parameter))) %>%
  ggplot(aes(x = model, y = median, colour = group)) +
  geom_pointrange(aes(ymin = q2.5, ymax = q97.5),
                  position = position_dodge(width = 0.5), size = 0.3) +
  facet_wrap(~ parameter, scales = "free_y") +
  labs(x = NULL, y = "Population median (95% interval)") +
  theme_bw(base_size = 9) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = "top")
ggsave(file.path(out_dir, "population_medians.png"), p_med, width = 11, height = 8, dpi = 150)

##################################################
## 2. LOO COMPARISONS WITHIN EACH GROUP
##################################################

sink(file.path(out_dir, "loo_comparison.txt"), split = TRUE)
for (g in groups) {
  f <- list.files(file.path("stan/results/loo", g), pattern = "\\.rdata$")
  if (length(f) < 2) next
  L <- map(f, function(x) { e <- new.env(); load(file.path("stan/results/loo", g, x), envir = e); e$loo_result })
  names(L) <- sub("\\.rdata$", "", f)
  cat("=====", g, "\n")
  print(tibble(model = names(L),
               elpd_loo = map_dbl(L, ~ .x$estimates["elpd_loo", 1]),
               se = map_dbl(L, ~ .x$estimates["elpd_loo", 2]),
               p_loo = map_dbl(L, ~ .x$estimates["p_loo", 1]),
               max_pareto_k = map_dbl(L, ~ max(.x$diagnostics$pareto_k))))
  print(loo_compare(L), simplify = TRUE, digits = 1)
  cat("\n")
}
sink()

cat("Outputs written to", out_dir, "\n")
