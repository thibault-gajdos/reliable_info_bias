## Diagnostics and posterior checks for one fit of an instruction model
## (learning_2channel_instr, learning_2channel_instr_disc).
## Run from the project root, after fit_model.R:
##   Rscript analyse_fit.R <group_name> <model_name>
## Defaults: exp13_truthful, learning_2channel_instr_disc.
## Outputs: stan/results/analysis/<group_name>/<model_name>/

suppressMessages({
  library(tidyverse)
  library(cmdstanr)
  library(posterior)
  library(bayesplot)
  library(loo)
})

stopifnot(dir.exists("stan"), dir.exists("data"))  # must run from the project root

args <- commandArgs(trailingOnly = TRUE)
group_name <- if (length(args) >= 1) args[1] else "exp13_truthful"
model_name <- if (length(args) >= 2) args[2] else "learning_2channel_instr_disc"

fit_file <- file.path("stan/results/fits", group_name, paste0(model_name, ".rdata"))
loo_file <- file.path("stan/results/loo", group_name, paste0(model_name, ".rdata"))
out_dir  <- file.path("stan/results/analysis", group_name, model_name)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load(fit_file)  # fit, subjs, data_list
N      <- data_list$N
T_max  <- data_list$T_max
Tsubj  <- data_list$Tsubj
instr  <- data_list$instr
choice <- data_list$choice     # 1 = Blue, 2 = Red
feedback <- data_list$feedback # 1 = Blue correct, 0 = Red correct

## Subject parameters, in the order of the columns of params
## (four columns: model without learning, alpha0 = 0)
n_par <- fit$metadata()$stan_variable_sizes$params[2]
par_names <- if (n_par == 4) c("alpha", "beta", "lambda", "beta0") else
  c("alpha", "beta", "lambda", "alpha0", "beta0", "delta")
has <- function(p) p %in% par_names
k_of <- function(p) match(p, par_names)
base_pars <- intersect(c("alpha0", "beta0", "delta"), par_names)  # base-rate channel
## Group-level instruction parameters, when the model estimates them
group_pars <- intersect(c("rho", "delta_I"), fit$metadata()$stan_variables)
## Joint model of Experiment 13: True and Deceptive subjects in one fit
joint <- "mu_T_alpha" %in% fit$metadata()$stan_variables
sub_grp <- if (joint) ifelse(data_list$D == 1, "Deceptive", "True") else rep(group_name, N)
grp_levels <- unique(sub_grp)
on <- if (joint) which(data_list$offset_on == 1) else integer(0)  # parameters with a group difference
## Estimated subject parameters (alpha0 is fixed at 0 in variants J3 and JK;
## delta then has no effect)
est_pars <- if (joint && data_list$alpha0_zero == 1) setdiff(par_names, c("alpha0", "delta")) else par_names
base_pars <- intersect(base_pars, est_pars)
report <- file.path(out_dir, "report.txt")
sink(report, split = TRUE)
cat("Fit:", fit_file, "\n")
cat("Group:", group_name, " Model:", model_name, " N =", N, "\n\n")

##################################################
## 1. SAMPLER DIAGNOSTICS
##################################################

cat("== 1. Sampler diagnostics\n")
diag <- fit$diagnostic_summary(quiet = TRUE)
print(diag)
sd_draws <- fit$sampler_diagnostics(format = "draws_df")
cat("Total divergences:", sum(sd_draws$divergent__), "of", nrow(sd_draws), "\n")
cat("Mean step size by chain:",
    round(tapply(sd_draws$stepsize__, sd_draws$.chain, mean), 4), "\n")
cat("Mean leapfrog steps by chain:",
    round(tapply(sd_draws$n_leapfrog__, sd_draws$.chain, mean), 1), "\n\n")

##################################################
## 2. CONVERGENCE
##################################################

cat("== 2. Convergence (mu_pr, sigma_pr, params)\n")
conv <- fit$summary(c("mu_pr", if (joint) "gamma", "sigma_pr", group_pars, "params"),
                    "rhat", "ess_bulk", "ess_tail") %>%
  filter(!grepl(",7\\]", variable))  # column 7 of params repeats rho (fixed or group level)
write_csv(conv, file.path(out_dir, "convergence.csv"))
cat("max Rhat:", round(max(conv$rhat, na.rm = TRUE), 4),
    " min ESS bulk:", round(min(conv$ess_bulk, na.rm = TRUE)),
    " min ESS tail:", round(min(conv$ess_tail, na.rm = TRUE)), "\n")
flag <- conv %>% filter(rhat > 1.01 | ess_bulk < 400 | ess_tail < 400)
cat("Parameters with Rhat > 1.01 or ESS < 400:", nrow(flag), "\n")
if (nrow(flag) > 0) print(flag, n = 30)
cat("\n")

##################################################
## 3. GROUP-LEVEL SUMMARIES
##################################################

cat("== 3. Population medians and standard deviations\n")
mu_vars <- if (joint) c(paste0("mu_T_", est_pars), paste0("mu_D_", est_pars)) else paste0("mu_", par_names)
gamma_vars <- sprintf("gamma_eff[%d]", on)
grp <- fit$summary(c(mu_vars, gamma_vars, group_pars, "sigma_pr"),
                   median = median,
                   q2.5 = ~unname(quantile(.x, 0.025)),
                   q97.5 = ~unname(quantile(.x, 0.975)))
if ("alpha0" %in% est_pars) {
  prefixes <- if (joint) c("mu_T_", "mu_D_") else "mu_"
  for (pf in prefixes) {
    mu_d <- as_draws_df(fit$draws(paste0(pf, c("alpha", "alpha0"))))
    ratio_med <- mu_d[[paste0(pf, "alpha0")]] / mu_d[[paste0(pf, "alpha")]]
    grp <- bind_rows(grp, tibble(variable = paste0(pf, "alpha0 / ", pf, "alpha"),
                                 median = median(ratio_med),
                                 q2.5 = unname(quantile(ratio_med, 0.025)),
                                 q97.5 = unname(quantile(ratio_med, 0.975))))
  }
}
print(grp, n = 30)
write_csv(grp, file.path(out_dir, "group_summary.csv"))
cat("sigma_pr[k] is on the unconstrained scale; k follows", paste(par_names, collapse = ", "), "\n")
if (joint) {
  cat("gamma_eff[k]: Deceptive - True on the unconstrained scale (exp(gamma) is a ratio of medians for alpha and alpha0)\n")
  g_d <- as_draws_df(fit$draws(gamma_vars))
  for (v in gamma_vars) cat(v, "(", par_names[as.integer(str_match(v, "\\[(\\d+)\\]")[, 2])], "): P(gamma < 0) =",
                            round(mean(g_d[[v]] < 0), 3), "\n")
}
cat("\n")

##################################################
## 4. SUBJECT-LEVEL PARAMETERS
##################################################

pd <- as_draws_matrix(fit$draws("params"))
col_of <- function(n, k) sprintf("params[%d,%d]", n, k)
get_par <- function(n, k) as.numeric(pd[, col_of(n, k)])

subj_tab <- map_dfr(1:N, function(n) {
  vals <- map(k_of(est_pars), ~ get_par(n, .x))
  names(vals) <- est_pars
  if ("alpha0" %in% est_pars) vals[["alpha0/alpha"]] <- vals$alpha0 / vals$alpha
  tibble(
    subject = n, id = subjs[n], group = sub_grp[n], instr = instr[n],
    parameter = names(vals),
    median = map_dbl(vals, median),
    q2.5 = map_dbl(vals, ~ unname(quantile(.x, 0.025))),
    q97.5 = map_dbl(vals, ~ unname(quantile(.x, 0.975)))
  )
})
write_csv(subj_tab, file.path(out_dir, "subject_parameters.csv"))

p_subj <- subj_tab %>%
  mutate(parameter = factor(parameter, levels = unique(parameter))) %>%
  ggplot(aes(x = median, y = factor(subject), colour = group)) +
  geom_pointrange(aes(xmin = q2.5, xmax = q97.5), size = 0.2) +
  facet_wrap(~ parameter, scales = "free_x", nrow = 1) +
  labs(x = "Posterior median and 95% interval", y = "Subject") +
  theme_bw(base_size = 9)
ggsave(file.path(out_dir, "subject_parameters.png"), p_subj, width = 14, height = 6, dpi = 150)

## Posterior mass close to the bounds of the transformations
cat("== 4. Posterior mass close to the bounds (subjects with mass > 0.25)\n")
bounds <- map_dfr(1:N, function(n) {
  b <- tibble(subject = n, `P(lambda > 0.95)` = mean(get_par(n, k_of("lambda")) > 0.95))
  if ("alpha0" %in% est_pars) {
    b$`P(alpha0 < 0.05)` <- mean(get_par(n, k_of("alpha0")) < 0.05)
  }
  if (has("delta")) {
    b$`P(delta > 0.99)` <- mean(get_par(n, k_of("delta")) > 0.99)
    b$`P(delta < 0.05)` <- mean(get_par(n, k_of("delta")) < 0.05)
  }
  b
})
write_csv(bounds, file.path(out_dir, "bounds.csv"))
print(bounds %>% filter(if_any(-subject, ~ .x > 0.25)), n = N, width = Inf)
cat("\n")

##################################################
## 5. WITHIN-SUBJECT POSTERIOR CORRELATIONS
##################################################

cat("== 5. Within-subject posterior correlations (", paste(base_pars, collapse = ", "), ")\n")
pairs_bc <- if (length(base_pars) >= 2) combn(base_pars, 2, simplify = FALSE) else list()
if (length(pairs_bc) > 0) {
  pair_names <- map_chr(pairs_bc, ~ paste(.x, collapse = "_"))
  cors <- map_dfr(1:N, function(n) {
    r <- map_dbl(pairs_bc, ~ cor(get_par(n, k_of(.x[1])), get_par(n, k_of(.x[2]))))
    names(r) <- pair_names
    bind_cols(tibble(subject = n, group = sub_grp[n], instr = instr[n]), as_tibble_row(r))
  })
  write_csv(cors, file.path(out_dir, "within_subject_correlations.csv"))
  print(summary(cors[, pair_names]))
  cat("Subjects with |r| > 0.7:\n")
  print(cors %>% filter(if_any(all_of(pair_names), ~ abs(.x) > 0.7)), n = N)
  cat("\n")

  p_cor <- cors %>%
    pivot_longer(all_of(pair_names), names_to = "pair", values_to = "r") %>%
    ggplot(aes(r)) +
    geom_histogram(binwidth = 0.1, boundary = 0) +
    geom_vline(xintercept = 0, linetype = 2) +
    facet_wrap(~ pair) +
    coord_cartesian(xlim = c(-1, 1)) +
    labs(x = "Within-subject posterior correlation", y = "Number of subjects") +
    theme_bw()
  ggsave(file.path(out_dir, "within_subject_correlations.png"), p_cor, width = 9, height = 3.5, dpi = 150)
} else {
  cat("Fewer than two base-rate parameters: no correlation computed.\n\n")
}

##################################################
## 6. PAIRS PLOTS
##################################################

np <- nuts_params(fit)
png(file.path(out_dir, "pairs_group.png"), width = 1800, height = 1800, res = 150)
print(mcmc_pairs(fit$draws(c(if (joint) paste0("mu_T_", est_pars) else mu_vars, gamma_vars, group_pars)), np = np,
                 off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())
png(file.path(out_dir, "pairs_group_unconstrained.png"), width = 1800, height = 1800, res = 150)
print(mcmc_pairs(fit$draws(c(sprintf("mu_pr[%d]", k_of(est_pars)), sprintf("gamma[%d]", on), group_pars)), np = np,
                 off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())

pdf(file.path(out_dir, "pairs_subjects.pdf"), width = 10, height = 10)
for (n in 1:N) {
  print(mcmc_pairs(subset_draws(fit$draws("params"), variable = col_of(n, k_of(est_pars))),
                   off_diag_args = list(size = 0.5, alpha = 0.3)))
  grid::grid.text(sprintf("Subject %d (%s), %s, instr = %d", n, subjs[n], sub_grp[n], instr[n]),
                  y = 0.99, gp = grid::gpar(fontsize = 10))
}
invisible(dev.off())

##################################################
## 7. POSTERIOR PREDICTIVE CHECKS
##################################################

## Reference colour of each subject: the instructed colour in conditions B and R,
## otherwise the colour with the most feedback.
ref_col <- map_int(1:N, function(n) {
  if (instr[n] %in% 1:2) return(instr[n])
  if (mean(feedback[n, 1:Tsubj[n]]) >= 0.5) 1L else 2L
})

yp <- as_draws_matrix(fit$draws("y_pred"))
n_draws <- nrow(yp)
block_len <- 40
idx <- expand_grid(n = 1:N, t = 1:T_max) %>%
  filter(t <= Tsubj[n]) %>%
  mutate(col = sprintf("y_pred[%d,%d]", n, t),
         block = ceiling(t / block_len),
         obs_ref = as.integer(choice[cbind(n, t)] == ref_col[n]),
         ref = ref_col[n])
Y <- yp[, idx$col]                               # draws x trials
Y_ref <- sweep(Y, 2, idx$ref, FUN = "==") * 1    # 1 if the predicted choice is the reference colour

## 7a. Proportion of choices of the reference colour, by block
blocks <- sort(unique(idx$block))
ppc_block <- map_dfr(grp_levels, function(g) map_dfr(blocks, function(b) {
  j <- which(idx$block == b & sub_grp[idx$n] == g)
  pred <- rowMeans(Y_ref[, j, drop = FALSE])
  tibble(group = g, block = b, observed = mean(idx$obs_ref[j]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975))
}))
cat("== 7a. Choices of the reference colour by block (observed vs predicted)\n")
print(ppc_block)
write_csv(ppc_block, file.path(out_dir, "ppc_reference_colour_by_block.csv"))
p_block <- ggplot(ppc_block, aes(block)) +
  geom_ribbon(aes(ymin = pred_q2.5, ymax = pred_q97.5), fill = "grey80") +
  geom_line(aes(y = pred_median), colour = "grey30") +
  geom_point(aes(y = observed), size = 2) +
  geom_hline(yintercept = 0.5, linetype = 2) +
  facet_wrap(~ group) +
  labs(x = sprintf("Block (%d trials)", block_len),
       y = "Proportion of choices of the reference colour",
       title = "Observed (points), predicted (median, 95% band)") +
  theme_bw()
ggsave(file.path(out_dir, "ppc_reference_colour_by_block.png"), p_block,
       width = 4 + 3 * length(grp_levels), height = 4, dpi = 150)

## 7b. Dependence on the previous feedback, within subject:
## for each subject, P(choice = Blue | previous feedback Blue) - P(choice = Blue | previous feedback Red),
## then averaged over subjects. Computing it within subject removes the between-subject
## association between the base-rate colour and the choices.
prev <- idx %>% filter(t >= 2) %>%
  mutate(prev_fb = feedback[cbind(n, t - 1)],
         obs_blue = as.integer(choice[cbind(n, t)] == 1))
Yb <- (yp[, prev$col] == 1) * 1
subj_ok <- prev %>% group_by(n) %>%
  summarise(ok = any(prev_fb == 1) & any(prev_fb == 0), .groups = "drop") %>%
  filter(ok) %>% pull(n)
obs_s <- sapply(subj_ok, function(s) {
  j1 <- which(prev$n == s & prev$prev_fb == 1); j0 <- which(prev$n == s & prev$prev_fb == 0)
  mean(prev$obs_blue[j1]) - mean(prev$obs_blue[j0])
})
pred_s <- sapply(subj_ok, function(s) {
  j1 <- which(prev$n == s & prev$prev_fb == 1); j0 <- which(prev$n == s & prev$prev_fb == 0)
  rowMeans(Yb[, j1, drop = FALSE]) - rowMeans(Yb[, j0, drop = FALSE])
})
hist_tab <- map_dfr(grp_levels, function(g) {
  k <- which(sub_grp[subj_ok] == g)
  pred <- rowMeans(pred_s[, k, drop = FALSE])
  tibble(group = g, n_subjects = length(k), observed = mean(obs_s[k]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975),
         ppp = mean(pred >= mean(obs_s[k])))
})
cat("\n== 7b. Effect of the previous feedback on choosing Blue (within subject, mean over subjects)\n")
print(hist_tab, width = Inf)
write_csv(hist_tab, file.path(out_dir, "ppc_previous_feedback.csv"))
p_hist <- map_dfr(grp_levels, function(g) {
  k <- which(sub_grp[subj_ok] == g)
  tibble(group = g, d = rowMeans(pred_s[, k, drop = FALSE]))
}) %>%
  ggplot(aes(d)) +
  geom_histogram(bins = 40, fill = "grey70") +
  geom_vline(data = hist_tab, aes(xintercept = observed), linewidth = 1) +
  facet_wrap(~ group) +
  labs(x = "Within-subject P(Blue | prev. Blue) - P(Blue | prev. Red), mean over subjects",
       y = "Draws", title = "Previous-feedback effect: predicted (histogram), observed (line)") +
  theme_bw()
ggsave(file.path(out_dir, "ppc_previous_feedback.png"), p_hist,
       width = 4 + 3 * length(grp_levels), height = 4, dpi = 150)

## 7c. Accuracy (choice = feedback colour), by subject
acc <- idx %>% mutate(fbcol = ifelse(feedback[cbind(n, t)] == 1, 1L, 2L))
Ya <- sweep(Y, 2, acc$fbcol, FUN = "==") * 1
ppc_acc <- map_dfr(1:N, function(s) {
  j <- which(acc$n == s)
  pred <- rowMeans(Ya[, j, drop = FALSE])
  tibble(subject = s, group = sub_grp[s],
         observed = mean(choice[cbind(acc$n[j], acc$t[j])] == acc$fbcol[j]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975))
})
write_csv(ppc_acc, file.path(out_dir, "ppc_accuracy_by_subject.csv"))
cat("\n== 7c. Accuracy: subjects outside the 95% predictive interval:",
    sum(ppc_acc$observed < ppc_acc$pred_q2.5 | ppc_acc$observed > ppc_acc$pred_q97.5),
    "of", N, "\n")

## 7d. Early dynamics: choices of the reference colour in bins of 10 trials
## over the first 80 trials, observed vs predicted. A bias towards the
## reference colour that builds up over trials gives observed values closer
## to 0.5 than predicted in the first bins. For the joint model, the same for
## the difference True - Deceptive.
bin_len <- 10
n_early <- 80
early <- idx %>% mutate(j = row_number()) %>% filter(t <= n_early) %>%
  mutate(bin = ceiling(t / bin_len))
bins <- sort(unique(early$bin))
## Observed proportion and predicted proportions (one per draw) for a set of trials
rate <- function(j) list(obs = mean(idx$obs_ref[j]), pred = rowMeans(Y_ref[, j, drop = FALSE]))
summ <- function(label, period, r) tibble(
  group = label, period = period, observed = r$obs,
  pred_median = median(r$pred), pred_q2.5 = unname(quantile(r$pred, 0.025)),
  pred_q97.5 = unname(quantile(r$pred, 0.975)), ppp = mean(r$pred >= r$obs))
rate_diff <- function(a, b) list(obs = a$obs - b$obs, pred = a$pred - b$pred)

rates_bin <- map(set_names(grp_levels), function(g) map(bins, function(b)
  rate(early$j[early$bin == b & sub_grp[early$n] == g])))
ppc_early <- map_dfr(grp_levels, function(g) map_dfr(seq_along(bins), function(k)
  summ(g, sprintf("%d-%d", (bins[k] - 1) * bin_len + 1, bins[k] * bin_len),
       rates_bin[[g]][[k]])))
if (joint) {
  ppc_early <- bind_rows(ppc_early, map_dfr(seq_along(bins), function(k)
    summ("True - Deceptive", sprintf("%d-%d", (bins[k] - 1) * bin_len + 1, bins[k] * bin_len),
         rate_diff(rates_bin[["True"]][[k]], rates_bin[["Deceptive"]][[k]]))))
}
cat("\n== 7d. Choices of the reference colour in the first", n_early, "trials, by bins of",
    bin_len, "trials (ppp = P(predicted >= observed))\n")
print(ppc_early, n = Inf)
write_csv(ppc_early, file.path(out_dir, "ppc_reference_colour_early.csv"))

## Summary: change between the first 20 trials and trials 41 to the end
rate_early <- function(g) rate(which(idx$t <= 20 & sub_grp[idx$n] == g))
rate_late <- function(g) rate(which(idx$t > 40 & sub_grp[idx$n] == g))
change <- map(set_names(grp_levels), function(g) rate_diff(rate_late(g), rate_early(g)))
ppc_change <- map_dfr(grp_levels, function(g) summ(g, "(41-end) - (1-20)", change[[g]]))
if (joint) {
  ppc_change <- bind_rows(ppc_change, summ("True - Deceptive", "(41-end) - (1-20)",
                                           rate_diff(change[["True"]], change[["Deceptive"]])))
}
cat("\n== 7d (summary). Change in the choices of the reference colour, trials 41-end minus trials 1-20\n")
print(ppc_change)
write_csv(ppc_change, file.path(out_dir, "ppc_reference_colour_change.csv"))

p_early <- ppc_early %>%
  mutate(period = factor(period, levels = unique(period))) %>%
  ggplot(aes(period, group = 1)) +
  geom_ribbon(aes(ymin = pred_q2.5, ymax = pred_q97.5), fill = "grey80") +
  geom_line(aes(y = pred_median), colour = "grey30") +
  geom_point(aes(y = observed), size = 2) +
  facet_wrap(~ group, scales = "free_y") +
  labs(x = "Trials", y = "Proportion of choices of the reference colour",
       title = "First trials: observed (points), predicted (median, 95% band)") +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave(file.path(out_dir, "ppc_reference_colour_early.png"), p_early,
       width = 4 + 3 * length(unique(ppc_early$group)), height = 4, dpi = 150)

## 7e. Choices of the reference colour as a function of the sample evidence E,
## observed vs predicted. E is the sum over the samples of logit(pi), counted
## positively for a sample of the reference colour and negatively otherwise.
## E depends only on the stimuli (no alpha, beta or lambda). Trials are grouped
## in five bins of E; in each bin, the predicted proportion uses the stimuli
## actually shown. For the joint model, the difference True - Deceptive is
## also given on the logit scale. If the two groups have the same weight of
## the samples and differ only by a constant bias, this difference is about
## the same in all bins; a difference that changes with E requires the groups
## to weight the samples differently.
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
rate_E <- function(g, b) rate(which(sub_grp[idx$n] == g & E_bin == b))
ppc_E <- map_dfr(grp_levels, function(g) map_dfr(E_levels, function(b)
  summ(g, b, rate_E(g, b)) %>%
    mutate(n_trials = sum(sub_grp[idx$n] == g & E_bin == b))))
if (joint) {
  ppc_E <- bind_rows(ppc_E, map_dfr(E_levels, function(b) {
    a <- rate_E("True", b); d <- rate_E("Deceptive", b)
    summ("True - Deceptive (logit)", b,
         list(obs = qlogis(a$obs) - qlogis(d$obs),
              pred = qlogis(a$pred) - qlogis(d$pred))) %>%
      mutate(n_trials = NA_integer_)
  }))
}
ppc_E <- rename(ppc_E, E_bin = period)
cat("\n== 7e. Choices of the reference colour by bin of sample evidence E (ppp = P(predicted >= observed))\n")
print(ppc_E, n = Inf)
write_csv(ppc_E, file.path(out_dir, "ppc_reference_colour_by_evidence.csv"))

p_E <- ppc_E %>%
  mutate(E_bin = factor(E_bin, levels = E_levels)) %>%
  ggplot(aes(E_bin, group = 1)) +
  geom_ribbon(aes(ymin = pred_q2.5, ymax = pred_q97.5), fill = "grey80") +
  geom_line(aes(y = pred_median), colour = "grey30") +
  geom_point(aes(y = observed), size = 2) +
  facet_wrap(~ group, scales = "free_y") +
  labs(x = "Sample evidence for the reference colour, E",
       y = "Proportion of choices of the reference colour (logit difference in the last panel)",
       title = "Observed (points), predicted (median, 95% band)") +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave(file.path(out_dir, "ppc_reference_colour_by_evidence.png"), p_E,
       width = 4 + 3 * length(unique(ppc_E$group)), height = 4, dpi = 150)

##################################################
## 8. SUBJECTIVE PROBABILITY OF THE REFERENCE COLOUR
##################################################

if ("V_B" %in% fit$metadata()$stan_variables) {
  vb <- fit$summary("V_B", median = median) %>%
    mutate(n = as.integer(str_match(variable, "\\[(\\d+),")[, 2]),
           t = as.integer(str_match(variable, ",(\\d+)\\]")[, 2])) %>%
    filter(t <= Tsubj[n]) %>%
    mutate(V_ref = ifelse(ref_col[n] == 1, median, 1 - median))
  p_vb <- ggplot(vb, aes(t, V_ref, group = n)) +
    geom_line(alpha = 0.4) +
    stat_summary(aes(group = 1), fun = median, geom = "line", linewidth = 1, colour = "red") +
    geom_hline(yintercept = 0.5, linetype = 2) +
    labs(x = "Trial", y = "V_B of the reference colour (posterior median)",
         title = "Subjects (grey) and median across subjects (red)") +
    theme_bw()
  ggsave(file.path(out_dir, "V_B_reference_colour.png"), p_vb, width = 7, height = 4, dpi = 150)
}

##################################################
## 8b. TOTAL BIAS TOWARDS THE INSTRUCTED COLOUR
##################################################

## Constant part of the base-rate channel, multiplied by c so that it is
## positive towards the instructed colour, on the log-odds scale:
## K = c * alpha0 * mean_t logit(V_B) + beta0.
## Fits made before aligned_const was added store
## aligned_bias = c * (alpha0 * mean_t logit(V_B) + beta0) / alpha, in which
## beta0 is wrongly multiplied by c; K is then recovered as
## aligned_bias * alpha - c * beta0 + beta0.
## K is averaged over the subjects of each group. For the joint model,
## I = (K_True + K_Deceptive) / 2 is the effect of the instruction and
## F = (K_True - K_Deceptive) / 2 the effect of the feedback.
stan_vars <- fit$metadata()$stan_variables
if (any(c("aligned_const", "aligned_bias") %in% stan_vars)) {
  if ("aligned_const" %in% stan_vars) {
    K <- as.matrix(as_draws_matrix(fit$draws("aligned_const")))
  } else {
    c_sub <- ifelse(instr == 1, 1, -1)
    pd <- as_draws_matrix(fit$draws("params"))
    a  <- as.matrix(pd[, sprintf("params[%d,%d]", 1:N, k_of("alpha"))])
    b0 <- as.matrix(pd[, sprintf("params[%d,%d]", 1:N, k_of("beta0"))])
    K <- as.matrix(as_draws_matrix(fit$draws("aligned_bias"))) * a - sweep(b0, 2, c_sub, "*") + b0
  }
  K_g <- map(set_names(grp_levels), function(g) rowMeans(K[, which(sub_grp == g), drop = FALSE]))
  q_tab <- function(v, x) tibble(quantity = v, median = median(x),
                                 q2.5 = unname(quantile(x, 0.025)),
                                 q97.5 = unname(quantile(x, 0.975)),
                                 `P(> 0)` = mean(x > 0))
  K_tab <- map_dfr(grp_levels, function(g) q_tab(paste0("K (", g, ")"), K_g[[g]]))
  if (joint) {
    K_tab <- bind_rows(K_tab,
                       q_tab("I = (K_True + K_Deceptive) / 2", (K_g[["True"]] + K_g[["Deceptive"]]) / 2),
                       q_tab("F = (K_True - K_Deceptive) / 2", (K_g[["True"]] - K_g[["Deceptive"]]) / 2))
  }
  cat("\n== 8b. Total bias towards the instructed colour, log-odds: K = c * alpha0 * mean_t logit(V_B) + beta0, mean over the subjects of each group\n")
  print(K_tab)
  write_csv(K_tab, file.path(out_dir, "total_bias_by_group.csv"))
}

##################################################
## 8c. FINAL BELIEF REPORTS (EXPERIMENT 13)
##################################################

## At the end of the session, each subject reported which colour was more
## frequent: 1 = Blue, 2 = Red, 3 = does not know. The report is coded
## relative to the instructed colour: "instructed", "other" or "unsure".
## For each group and report category, the posterior of the mean of K
## (section 8b) over the subjects of the category is computed draw by draw,
## with the differences between the categories of a group.
exp13_files <- c("data/data_priorbelief_truthful_exp13.csv",
                 "data/data_priorbelief_deceptive_exp13.csv")
if (exists("K") && all(instr %in% 1:2) && all(file.exists(exp13_files))) {
  fb <- map_dfr(exp13_files, ~ read_csv(.x, show_col_types = FALSE) %>%
                  distinct(ParticipantPrivateID, FinalBelief))
  final <- fb$FinalBelief[match(subjs, fb$ParticipantPrivateID)]
  stopifnot(!anyNA(final), all(final %in% 1:3))
  report_levels <- c("instructed", "other", "unsure")
  report_cat <- case_when(final == 3 ~ "unsure",
                          final == instr ~ "instructed",
                          TRUE ~ "other")
  cat("\n== 8c. Final belief reports, relative to the instructed colour\n")
  rep_count <- table(group = sub_grp, report = factor(report_cat, levels = report_levels))
  print(rep_count)
  if (length(grp_levels) == 2) {
    cat("Fisher exact test, group x report: p =", signif(fisher.test(rep_count)$p.value, 3), "\n")
  }
  cells <- expand_grid(group = grp_levels, report = report_levels) %>%
    mutate(idx = map2(group, report, ~ which(sub_grp == .x & report_cat == .y))) %>%
    filter(lengths(idx) > 0)
  K_cell <- map(cells$idx, ~ rowMeans(K[, .x, drop = FALSE]))
  rep_tab <- map_dfr(seq_len(nrow(cells)), function(j)
    q_tab(sprintf("K (%s, report %s, n = %d)", cells$group[j], cells$report[j],
                  length(cells$idx[[j]])), K_cell[[j]]))
  for (g in grp_levels) {
    jj <- which(cells$group == g)
    if (length(jj) >= 2) for (p in combn(jj, 2, simplify = FALSE)) {
      rep_tab <- bind_rows(rep_tab, q_tab(sprintf("K difference (%s): %s - %s", g,
                                                  cells$report[p[1]], cells$report[p[2]]),
                                          K_cell[[p[1]]] - K_cell[[p[2]]]))
    }
  }
  print(rep_tab, n = Inf, width = Inf)
  write_csv(rep_tab, file.path(out_dir, "total_bias_by_report.csv"))
}

##################################################
## 9. LOO
##################################################

cat("\n== 9. LOO\n")
if (file.exists(loo_file)) {
  load(loo_file)  # loo_result
  print(loo_result)
} else {
  cat("No LOO file:", loo_file, "\n")
}

sink()
cat("\nOutputs written to", out_dir, "\n")
