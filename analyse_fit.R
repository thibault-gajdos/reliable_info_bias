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

par_names <- c("alpha", "beta", "lambda", "alpha0", "beta0", "delta")
## Group-level instruction parameters, when the model estimates them
group_pars <- intersect(c("rho", "delta_I"), fit$metadata()$stan_variables)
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
conv <- fit$summary(c("mu_pr", "sigma_pr", group_pars, "params"),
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
mu_vars <- c("mu_alpha", "mu_beta", "mu_lambda", "mu_alpha0", "mu_beta0", "mu_delta")
grp <- fit$summary(c(mu_vars, group_pars, "sigma_pr"),
                   median = median,
                   q2.5 = ~unname(quantile(.x, 0.025)),
                   q97.5 = ~unname(quantile(.x, 0.975)))
mu_d <- as_draws_df(fit$draws(c("mu_alpha", "mu_alpha0")))
ratio_med <- mu_d$mu_alpha0 / mu_d$mu_alpha
grp <- bind_rows(grp, tibble(variable = "mu_alpha0 / mu_alpha",
                             median = median(ratio_med),
                             q2.5 = unname(quantile(ratio_med, 0.025)),
                             q97.5 = unname(quantile(ratio_med, 0.975))))
print(grp, n = 30)
write_csv(grp, file.path(out_dir, "group_summary.csv"))
cat("sigma_pr[k] is on the unconstrained scale; k follows", paste(par_names, collapse = ", "), "\n\n")

##################################################
## 4. SUBJECT-LEVEL PARAMETERS
##################################################

pd <- as_draws_matrix(fit$draws("params"))
col_of <- function(n, k) sprintf("params[%d,%d]", n, k)
get_par <- function(n, k) as.numeric(pd[, col_of(n, k)])

subj_tab <- map_dfr(1:N, function(n) {
  vals <- map(1:6, ~ get_par(n, .x))
  ratio <- vals[[4]] / vals[[1]]
  tibble(
    subject = n, id = subjs[n], instr = instr[n],
    parameter = c(par_names, "alpha0/alpha"),
    median = c(map_dbl(vals, median), median(ratio)),
    q2.5 = c(map_dbl(vals, ~ quantile(.x, 0.025)), quantile(ratio, 0.025)),
    q97.5 = c(map_dbl(vals, ~ quantile(.x, 0.975)), quantile(ratio, 0.975))
  )
})
write_csv(subj_tab, file.path(out_dir, "subject_parameters.csv"))

p_subj <- subj_tab %>%
  mutate(parameter = factor(parameter, levels = c(par_names, "alpha0/alpha"))) %>%
  ggplot(aes(x = median, y = factor(subject))) +
  geom_pointrange(aes(xmin = q2.5, xmax = q97.5), size = 0.2) +
  facet_wrap(~ parameter, scales = "free_x", nrow = 1) +
  labs(x = "Posterior median and 95% interval", y = "Subject") +
  theme_bw(base_size = 9)
ggsave(file.path(out_dir, "subject_parameters.png"), p_subj, width = 14, height = 6, dpi = 150)

## Posterior mass close to the bounds of the transformations
cat("== 4. Posterior mass close to the bounds (subjects with mass > 0.25)\n")
bounds <- map_dfr(1:N, function(n) tibble(
  subject = n,
  `P(alpha > 5.7)`   = mean(get_par(n, 1) > 5.7),
  `P(alpha0 > 5.7)`  = mean(get_par(n, 4) > 5.7),
  `P(alpha0 < 0.05)` = mean(get_par(n, 4) < 0.05),
  `P(delta > 0.99)`  = mean(get_par(n, 6) > 0.99),
  `P(delta < 0.05)`  = mean(get_par(n, 6) < 0.05),
  `P(lambda > 0.95)` = mean(get_par(n, 3) > 0.95)
))
write_csv(bounds, file.path(out_dir, "bounds.csv"))
print(bounds %>% filter(if_any(-subject, ~ .x > 0.25)), n = N, width = Inf)
cat("\n")

##################################################
## 5. WITHIN-SUBJECT POSTERIOR CORRELATIONS
##################################################

cat("== 5. Within-subject posterior correlations (alpha0, beta0, delta)\n")
cors <- map_dfr(1:N, function(n) {
  a0 <- get_par(n, 4); b0 <- get_par(n, 5); d <- get_par(n, 6)
  tibble(subject = n, instr = instr[n],
         a0_b0 = cor(a0, b0), a0_delta = cor(a0, d), b0_delta = cor(b0, d))
})
write_csv(cors, file.path(out_dir, "within_subject_correlations.csv"))
print(summary(cors[, c("a0_b0", "a0_delta", "b0_delta")]))
cat("Subjects with |r| > 0.7:\n")
print(cors %>% filter(abs(a0_b0) > 0.7 | abs(a0_delta) > 0.7 | abs(b0_delta) > 0.7), n = N)
cat("\n")

p_cor <- cors %>%
  pivot_longer(c(a0_b0, a0_delta, b0_delta), names_to = "pair", values_to = "r") %>%
  ggplot(aes(r)) +
  geom_histogram(binwidth = 0.1, boundary = 0) +
  geom_vline(xintercept = 0, linetype = 2) +
  facet_wrap(~ pair) +
  coord_cartesian(xlim = c(-1, 1)) +
  labs(x = "Within-subject posterior correlation", y = "Number of subjects") +
  theme_bw()
ggsave(file.path(out_dir, "within_subject_correlations.png"), p_cor, width = 9, height = 3.5, dpi = 150)

##################################################
## 6. PAIRS PLOTS
##################################################

np <- nuts_params(fit)
png(file.path(out_dir, "pairs_group.png"), width = 1200, height = 1200, res = 150)
print(mcmc_pairs(fit$draws(c("mu_alpha0", "mu_beta0", "mu_delta", group_pars)), np = np,
                 off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())
png(file.path(out_dir, "pairs_group_unconstrained.png"), width = 1200, height = 1200, res = 150)
print(mcmc_pairs(fit$draws(c("mu_pr[4]", "mu_pr[5]", "mu_pr[6]", group_pars)), np = np,
                 off_diag_args = list(size = 0.5, alpha = 0.3)))
invisible(dev.off())

pdf(file.path(out_dir, "pairs_subjects.pdf"), width = 7, height = 7)
for (n in 1:N) {
  print(mcmc_pairs(subset_draws(fit$draws("params"), variable = col_of(n, c(4, 5, 6))),
                   off_diag_args = list(size = 0.5, alpha = 0.3)))
  grid::grid.text(sprintf("Subject %d (%s), instr = %d", n, subjs[n], instr[n]),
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
ppc_block <- map_dfr(blocks, function(b) {
  j <- which(idx$block == b)
  pred <- rowMeans(Y_ref[, j, drop = FALSE])
  tibble(block = b, observed = mean(idx$obs_ref[j]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975))
})
cat("== 7a. Choices of the reference colour by block (observed vs predicted)\n")
print(ppc_block)
write_csv(ppc_block, file.path(out_dir, "ppc_reference_colour_by_block.csv"))
p_block <- ggplot(ppc_block, aes(block)) +
  geom_ribbon(aes(ymin = pred_q2.5, ymax = pred_q97.5), fill = "grey80") +
  geom_line(aes(y = pred_median), colour = "grey30") +
  geom_point(aes(y = observed), size = 2) +
  geom_hline(yintercept = 0.5, linetype = 2) +
  labs(x = sprintf("Block (%d trials)", block_len),
       y = "Proportion of choices of the reference colour",
       title = "Observed (points), predicted (median, 95% band)") +
  theme_bw()
ggsave(file.path(out_dir, "ppc_reference_colour_by_block.png"), p_block, width = 6, height = 4, dpi = 150)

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
obs_hist <- mean(obs_s)
pred_hist <- rowMeans(pred_s)
cat("\n== 7b. Effect of the previous feedback on choosing Blue (within subject, mean over",
    length(subj_ok), "subjects)\n")
cat("observed:", round(obs_hist, 3),
    " predicted median:", round(median(pred_hist), 3),
    " 95%:", round(quantile(pred_hist, c(0.025, 0.975)), 3),
    " posterior predictive p:", round(mean(pred_hist >= obs_hist), 3), "\n")
p_hist <- ggplot(tibble(d = pred_hist), aes(d)) +
  geom_histogram(bins = 40, fill = "grey70") +
  geom_vline(xintercept = obs_hist, linewidth = 1) +
  labs(x = "Within-subject P(Blue | prev. Blue) - P(Blue | prev. Red), mean over subjects",
       y = "Draws", title = "Previous-feedback effect: predicted (histogram), observed (line)") +
  theme_bw()
ggsave(file.path(out_dir, "ppc_previous_feedback.png"), p_hist, width = 6, height = 4, dpi = 150)

## 7c. Accuracy (choice = feedback colour), by subject
acc <- idx %>% mutate(fbcol = ifelse(feedback[cbind(n, t)] == 1, 1L, 2L))
Ya <- sweep(Y, 2, acc$fbcol, FUN = "==") * 1
ppc_acc <- map_dfr(1:N, function(s) {
  j <- which(acc$n == s)
  pred <- rowMeans(Ya[, j, drop = FALSE])
  tibble(subject = s,
         observed = mean(choice[cbind(acc$n[j], acc$t[j])] == acc$fbcol[j]),
         pred_median = median(pred),
         pred_q2.5 = quantile(pred, 0.025), pred_q97.5 = quantile(pred, 0.975))
})
write_csv(ppc_acc, file.path(out_dir, "ppc_accuracy_by_subject.csv"))
cat("\n== 7c. Accuracy: subjects outside the 95% predictive interval:",
    sum(ppc_acc$observed < ppc_acc$pred_q2.5 | ppc_acc$observed > ppc_acc$pred_q97.5),
    "of", N, "\n")

##################################################
## 8. SUBJECTIVE PROBABILITY OF THE REFERENCE COLOUR
##################################################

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
