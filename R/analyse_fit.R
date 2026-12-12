## Diagnostics, posterior summaries and posterior predictive checks for one fit.
## Run from the project root, after R/fit_model.R:
##   Rscript R/analyse_fit.R <experiment> <model>
## Outputs: results/analysis/<experiment>/<model>/ (report.txt, tables, figures;
##   traces_*.png and ranks_*.png: trace and rank plots of the chains)

suppressMessages({
  library(tidyverse)
  library(cmdstanr)
  library(posterior)
  library(bayesplot)
  library(loo)
})

stopifnot(dir.exists("stan"), dir.exists("data"))  # must run from the project root

args <- commandArgs(trailingOnly = TRUE)
experiment <- if (length(args) >= 1) args[1] else "exp13"
model      <- if (length(args) >= 2) args[2] else "constant_bias"

fit_file <- file.path("results/fits", experiment, paste0(model, ".rdata"))
loo_file <- file.path("results/loo", experiment, paste0(model, ".rdata"))
out_dir  <- file.path("results/analysis", experiment, model)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load(fit_file)  # fit, subjs, data_list, subj_info, model_info
N        <- data_list$N
T_max    <- data_list$T_max
Tsubj    <- data_list$Tsubj
choice   <- data_list$choice    # 1 = Blue, 2 = Red
feedback <- data_list$feedback  # 1 = Blue correct, 0 = Red correct
ref_col  <- data_list$ref       # reference colour: 1 = Blue, 2 = Red
label    <- subj_info$label     # Unaware / Aware, Undirected, True / Deceptive
labels   <- unique(label)

## Columns of params, and the subject parameters that are estimated
learning <- model_info$stan %in% c("base_rate_learning", "base_rate_learning_groups")
par_names <- if (learning) c("alpha", "beta", "lambda", "alpha0", "beta0", "delta", "kappa", "V0") else
  c("alpha", "beta", "lambda", "K")
est_pars <- c("alpha", "beta", "lambda")
if (learning) {
  if (data_list$alpha0_fixed == 0) est_pars <- c(est_pars, "alpha0")
  if (data_list$beta0_on == 1) est_pars <- c(est_pars, "beta0")
  if (data_list$delta_fixed == 0) est_pars <- c(est_pars, "delta")
  if (isTRUE(data_list$kappa_on == 1)) est_pars <- c(est_pars, "kappa")
  if (isTRUE(data_list$v0_on == 1)) est_pars <- c(est_pars, "V0")
} else if (data_list$bias_on == 1) {
  est_pars <- c(est_pars, "K")
}
k_of <- function(p) match(p, par_names)

## Population-level variables with at least one element
sizes <- fit$metadata()$stan_variable_sizes
present <- function(v) v[v %in% names(sizes) & map_lgl(v, ~ prod(sizes[[.x]]) > 0)]
hyper_vars <- present(c("mu_pr", "sigma_pr", "mu_K", "sigma_K", "mu_a0", "sigma_a0",
                        "mu_b0", "sigma_b0", "mu_d", "sigma_d", "mu_k", "sigma_k",
                        "mu_v", "sigma_v", "d_a", "d_a0", "d_b0", "d_k"))
mu_vars <- c(paste0("mu_", intersect(est_pars, c("alpha", "beta", "lambda", "alpha0", "beta0", "delta", "kappa", "V0"))),
             present("mu_K"))

report <- file.path(out_dir, "report.txt")
sink(report, split = TRUE)
cat("Fit:", fit_file, "\n")
cat("Experiment:", experiment, " Model:", model, " N =", N, "\n")
print(count(subj_info, group, label))
cat("Estimated subject parameters:", paste(est_pars, collapse = ", "), "\n\n")

##################################################
## 1. SAMPLER DIAGNOSTICS
##################################################

cat("== 1. Sampler diagnostics\n")
print(fit$diagnostic_summary(quiet = TRUE))
sd_draws <- fit$sampler_diagnostics(format = "draws_df")
cat("Total divergences:", sum(sd_draws$divergent__), "of", nrow(sd_draws), "\n")
cat("Mean step size by chain:",
    round(tapply(sd_draws$stepsize__, sd_draws$.chain, mean), 4), "\n")
cat("Mean leapfrog steps by chain:",
    round(tapply(sd_draws$n_leapfrog__, sd_draws$.chain, mean), 1), "\n\n")

##################################################
## 2. CONVERGENCE
##################################################

cat("== 2. Convergence (population parameters and estimated subject parameters)\n")
subj_vars <- as.vector(outer(1:N, k_of(est_pars), function(n, k) sprintf("params[%d,%d]", n, k)))
conv <- fit$summary(c(hyper_vars, subj_vars), "rhat", "ess_bulk", "ess_tail")
write_csv(conv, file.path(out_dir, "convergence.csv"))
cat("max Rhat:", round(max(conv$rhat, na.rm = TRUE), 4),
    " min ESS bulk:", round(min(conv$ess_bulk, na.rm = TRUE)),
    " min ESS tail:", round(min(conv$ess_tail, na.rm = TRUE)), "\n")
flag <- conv %>% filter(rhat > 1.01 | ess_bulk < 400 | ess_tail < 400)
cat("Parameters with Rhat > 1.01 or ESS < 400:", nrow(flag), "\n")
if (nrow(flag) > 0) print(flag, n = 30)
cat("\n")

## Trace plots and rank plots of the chains (one colour per chain): the
## population parameters on the sampling scale, and the 12 parameters with the
## lowest bulk ESS. A rank plot shows, for each chain, the histogram of the ranks
## of its draws among all draws; well-mixed chains give flat, overlapping
## histograms.
chain_plots <- function(vars, name) {
  d <- fit$draws(vars)
  ## params[n,k] is renamed "<parameter> (subject n)"
  v <- variables(d)
  m <- regmatches(v, regexec("^params\\[(\\d+),(\\d+)\\]$", v))
  variables(d) <- map2_chr(v, m, function(v, x)
    if (length(x) == 3) sprintf("%s (subject %s)", par_names[as.integer(x[3])], x[2]) else v)
  h <- 1.2 + 1.6 * ceiling(length(v) / 3)
  ggsave(file.path(out_dir, paste0("traces_", name, ".png")),
         mcmc_trace(d, facet_args = list(ncol = 3)) + scale_colour_brewer(palette = "Dark2") +
           theme_bw(base_size = 8),
         width = 10, height = h, dpi = 120)
  ggsave(file.path(out_dir, paste0("ranks_", name, ".png")),
         mcmc_rank_overlay(d, facet_args = list(ncol = 3)) + scale_colour_brewer(palette = "Dark2") +
           theme_bw(base_size = 8),
         width = 10, height = h, dpi = 120)
}
chain_plots(hyper_vars, "population")
chain_plots(conv %>% arrange(ess_bulk) %>% slice_head(n = 12) %>% pull(variable), "lowest_ess")

##################################################
## 3. POPULATION SUMMARIES
##################################################

## mu_x: population median of x; mu_K[g]: population mean of K in group g;
## sigma_*: standard deviations between subjects, on the unconstrained scale.
cat("== 3. Population medians and standard deviations\n")
grp_tab <- fit$summary(c(mu_vars, present(c("sigma_pr", "sigma_K", "sigma_a0", "sigma_b0", "sigma_d", "sigma_k", "sigma_v",
                                            "ratio_alpha", "ratio_alpha0", "ratio_kappa", "diff_beta0"))),
                       median = median,
                       q2.5 = ~unname(quantile(.x, 0.025)),
                       q97.5 = ~unname(quantile(.x, 0.975)))
print(grp_tab, n = 30)
write_csv(grp_tab, file.path(out_dir, "population_summary.csv"))
cat("sigma_pr follows alpha (log scale), beta, lambda (probit scale)\n")
if ("mu_K" %in% mu_vars) cat("mu_K[g]: groups", paste(unique(subj_info$group[order(subj_info$grp)]), collapse = ", "), "\n")
if (length(present(c("d_a", "d_a0", "d_b0", "d_k"))) > 0)
  cat("ratio_* and diff_beta0:", unique(label[data_list$lab == 2]), "relative to",
      unique(label[data_list$lab == 1]), "\n")
cat("\n")

##################################################
## 4. SUBJECT PARAMETERS
##################################################

pd <- as_draws_matrix(fit$draws("params"))
get_par <- function(n, p) as.numeric(pd[, sprintf("params[%d,%d]", n, k_of(p))])
subj_tab <- map_dfr(1:N, function(n) map_dfr(est_pars, function(p) {
  x <- get_par(n, p)
  tibble(subject = n, id = subjs[n], label = label[n], parameter = p,
         median = median(x), q2.5 = unname(quantile(x, 0.025)),
         q97.5 = unname(quantile(x, 0.975)))
}))
write_csv(subj_tab, file.path(out_dir, "subject_parameters.csv"))
p_subj <- subj_tab %>%
  mutate(parameter = factor(parameter, levels = est_pars)) %>%
  ggplot(aes(x = median, y = factor(subject), colour = label)) +
  geom_pointrange(aes(xmin = q2.5, xmax = q97.5), size = 0.2) +
  facet_wrap(~ parameter, scales = "free_x", nrow = 1) +
  labs(x = "Posterior median and 95% interval", y = "Subject", colour = NULL) +
  theme_bw(base_size = 9)
ggsave(file.path(out_dir, "subject_parameters.png"), p_subj,
       width = 3 + 2.5 * length(est_pars), height = 6 + N / 20, dpi = 150)

##################################################
## 5. PAIRS PLOTS
##################################################

## 1000 draws, equally spaced, are enough to show the correlations
thin <- function(d) thin_draws(d, thin = max(1, niterations(d) %/% 250))
png(file.path(out_dir, "pairs_population.png"), width = 1200, height = 1200, res = 120)
print(mcmc_pairs(thin(fit$draws(mu_vars)), off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())
png(file.path(out_dir, "pairs_population_unconstrained.png"), width = 1600, height = 1600, res = 120)
print(mcmc_pairs(thin(fit$draws(hyper_vars)), off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())
dir.create(file.path(out_dir, "pairs_subjects"), showWarnings = FALSE)
for (n in 1:N) {
  v <- sprintf("params[%d,%d]", n, k_of(est_pars))
  png(file.path(out_dir, "pairs_subjects", sprintf("subject_%02d.png", n)),
      width = 900, height = 900, res = 110)
  print(mcmc_pairs(thin(subset_draws(fit$draws("params"), variable = v)),
                   off_diag_args = list(size = 0.5, alpha = 0.3)))
  grid::grid.text(sprintf("Subject %d (%s), %s", n, subjs[n], label[n]),
                  y = 0.99, gp = grid::gpar(fontsize = 10))
  invisible(dev.off())
}

##################################################
## 6. POSTERIOR PREDICTIVE CHECKS
##################################################

## Each draw gives a simulated choice per trial (y_pred), with the stimuli
## actually shown. A statistic is computed on the observed choices and on each
## simulated data set; ppp = P(simulated >= observed).
yp <- as_draws_matrix(fit$draws("y_pred"))
idx <- expand_grid(n = 1:N, t = 1:T_max) %>%
  filter(t <= Tsubj[n]) %>%
  mutate(col = sprintf("y_pred[%d,%d]", n, t),
         lab = label[n],
         obs_ref = as.integer(choice[cbind(n, t)] == ref_col[n]))
Y <- yp[, idx$col]                                  # draws x trials
Y_ref <- sweep(Y, 2, ref_col[idx$n], FUN = "==") * 1 # 1 if the choice is the reference colour
rate <- function(j) list(obs = mean(idx$obs_ref[j]), pred = rowMeans(Y_ref[, j, drop = FALSE]))
summ <- function(lab, x, r) tibble(
  label = lab, x = x, observed = r$obs,
  pred_median = median(r$pred), pred_q2.5 = unname(quantile(r$pred, 0.025)),
  pred_q97.5 = unname(quantile(r$pred, 0.975)), ppp = mean(r$pred >= r$obs))
ppc_plot <- function(tab, xlab, ylab, file) {
  p <- tab %>%
    mutate(x = factor(x, levels = unique(x))) %>%
    ggplot(aes(x, group = 1)) +
    geom_ribbon(aes(ymin = pred_q2.5, ymax = pred_q97.5), fill = "grey80") +
    geom_line(aes(y = pred_median), colour = "grey30") +
    geom_point(aes(y = observed), size = 2) +
    facet_wrap(~ label, scales = "free_y") +
    labs(x = xlab, y = ylab, title = "Observed (points), predicted (median, 95% band)") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  ggsave(file.path(out_dir, file), p, width = 4 + 3 * length(unique(tab$label)), height = 4, dpi = 150)
}

## 6a. Choices of the reference colour, by block of 40 trials
block_len <- 40
idx$block <- ceiling(idx$t / block_len)
ppc_block <- map_dfr(labels, function(g) map_dfr(sort(unique(idx$block)), function(b)
  summ(g, b, rate(which(idx$block == b & idx$lab == g)))))
cat("== 6a. Choices of the reference colour by block of", block_len, "trials\n")
print(rename(ppc_block, block = x), n = Inf)
write_csv(rename(ppc_block, block = x), file.path(out_dir, "ppc_reference_colour_by_block.csv"))
ppc_plot(ppc_block, sprintf("Block (%d trials)", block_len),
         "Reference-colour choices (proportion)", "ppc_reference_colour_by_block.png")

## 6b. Accuracy (choice = colour of the feedback), by subject
fb_col <- ifelse(feedback[cbind(idx$n, idx$t)] == 1, 1L, 2L)
Ya <- sweep(Y, 2, fb_col, FUN = "==") * 1
ppc_acc <- map_dfr(1:N, function(s) {
  j <- which(idx$n == s)
  pred <- rowMeans(Ya[, j, drop = FALSE])
  tibble(subject = s, label = label[s],
         observed = mean(choice[cbind(idx$n[j], idx$t[j])] == fb_col[j]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975))
})
write_csv(ppc_acc, file.path(out_dir, "ppc_accuracy_by_subject.csv"))
cat("\n== 6b. Accuracy: subjects outside the 95% predictive interval:",
    sum(ppc_acc$observed < ppc_acc$pred_q2.5 | ppc_acc$observed > ppc_acc$pred_q97.5),
    "of", N, "\n")

## 6c. Choices of the reference colour by bin of sample evidence E.
## E is the sum over the samples of logit(pi), counted positively for a sample
## of the reference colour and negatively otherwise; it depends only on the
## stimuli. In exp13, the difference True - Deceptive is also given on the
## logit scale.
E_trial <- map_dbl(seq_len(nrow(idx)), function(k) {
  n <- idx$n[k]; t <- idx$t[k]; s <- seq_len(data_list$sample[n, t])
  l <- qlogis(data_list$proba[n, t, s])
  sum(ifelse(data_list$color[n, t, s] == ref_col[n], l, -l))
})
E_levels <- c("E <= -1", "-1 < E < 0", "E = 0", "0 < E < 1", "E >= 1")
E_bin <- case_when(E_trial <= -1 ~ E_levels[1],
                   E_trial < -1e-9 ~ E_levels[2],
                   E_trial <= 1e-9 ~ E_levels[3],
                   E_trial < 1 ~ E_levels[4],
                   TRUE ~ E_levels[5])
rate_E <- function(g, b) rate(which(idx$lab == g & E_bin == b))
ppc_E <- map_dfr(labels, function(g) map_dfr(E_levels, function(b)
  summ(g, b, rate_E(g, b)) %>% mutate(n_trials = sum(idx$lab == g & E_bin == b))))
if (experiment == "exp13") {
  ppc_E <- bind_rows(ppc_E, map_dfr(E_levels, function(b) {
    a <- rate_E("True", b); d <- rate_E("Deceptive", b)
    summ("True - Deceptive (logit)", b,
         list(obs = qlogis(a$obs) - qlogis(d$obs), pred = qlogis(a$pred) - qlogis(d$pred))) %>%
      mutate(n_trials = NA_integer_)
  }))
}
cat("\n== 6c. Choices of the reference colour by bin of sample evidence E\n")
print(rename(ppc_E, E_bin = x), n = Inf, width = Inf)
write_csv(rename(ppc_E, E_bin = x), file.path(out_dir, "ppc_reference_colour_by_evidence.csv"))
ppc_plot(ppc_E, "Sample evidence for the reference colour, E",
         "Reference-colour choices (proportion; logit difference)",
         "ppc_reference_colour_by_evidence.png")

##################################################
## 7. CONSTANT BIAS TOWARDS THE REFERENCE COLOUR
##################################################

## K: constant bias of each subject towards the reference colour, on the
## log-odds scale. In constant_bias it is a parameter; in the learning models
## it is computed as o * (alpha0 * mean_t logit(V_B) + beta0 * c).
## The table gives the mean of K over the subjects of each label, draw by draw.
## exp13: I = (K_True + K_Deceptive) / 2 (instruction) and
##        F = (K_True - K_Deceptive) / 2 (feedback).
## exp11: difference Aware - Unaware.
if ("K" %in% names(sizes) && (learning || data_list$bias_on == 1)) {
  K <- as.matrix(as_draws_matrix(fit$draws("K")))
  K_lab <- map(set_names(labels), function(g) rowMeans(K[, which(label == g), drop = FALSE]))
  q_tab <- function(v, x) tibble(quantity = v, median = median(x),
                                 q2.5 = unname(quantile(x, 0.025)),
                                 q97.5 = unname(quantile(x, 0.975)),
                                 `P(> 0)` = mean(x > 0))
  K_tab <- map_dfr(labels, function(g) q_tab(sprintf("K (%s, n = %d)", g, sum(label == g)), K_lab[[g]]))
  if (experiment == "exp13") {
    K_tab <- bind_rows(K_tab,
                       q_tab("I = (K_True + K_Deceptive) / 2", (K_lab$True + K_lab$Deceptive) / 2),
                       q_tab("F = (K_True - K_Deceptive) / 2", (K_lab$True - K_lab$Deceptive) / 2))
  }
  if (experiment == "exp11") {
    K_tab <- bind_rows(K_tab, q_tab("K (Aware) - K (Unaware)", K_lab$Aware - K_lab$Unaware))
  }
  cat("\n== 7. Constant bias K towards the reference colour (log-odds), mean over the subjects of each label\n")
  print(K_tab, width = Inf)
  write_csv(K_tab, file.path(out_dir, "constant_bias_by_label.csv"))

  ## Individual K, sorted, coloured by label: two clusters of subjects would
  ## show as two groups of medians
  K_subj <- tibble(subject = 1:N, label = label,
                   median = apply(K, 2, median),
                   q2.5 = apply(K, 2, quantile, 0.025),
                   q97.5 = apply(K, 2, quantile, 0.975)) %>%
    arrange(median) %>% mutate(rank = row_number())
  p_K <- ggplot(K_subj, aes(x = median, y = rank, colour = label)) +
    geom_vline(xintercept = 0, linetype = 2) +
    geom_pointrange(aes(xmin = q2.5, xmax = q97.5), size = 0.2) +
    labs(x = "K: posterior median and 95% interval (log-odds)", y = "Subjects, sorted by K",
         colour = NULL) +
    theme_bw()
  ggsave(file.path(out_dir, "constant_bias_subjects.png"), p_K, width = 7, height = 3 + N / 12, dpi = 150)
}

##################################################
## 8. LOO
##################################################

cat("\n== 8. LOO\n")
if (file.exists(loo_file)) {
  load(loo_file)  # loo_result
  print(loo_result)
} else {
  cat("No LOO file:", loo_file, "\n")
}

sink()
cat("\nOutputs written to", out_dir, "\n")
