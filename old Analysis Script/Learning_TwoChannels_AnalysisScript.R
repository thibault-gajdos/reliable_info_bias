# ============================================================================
# ORIGINAL LEARNING_2CHANNELS (NO INSTRUCTION, NO ETA)
# Five-group figures, posterior summaries, and posterior contrasts
# Run with Source in RStudio. Does not refit models or run LOO.
# ============================================================================

suppressPackageStartupMessages({
  library(cmdstanr)
  library(posterior)
  library(ggplot2)
  library(dplyr)
  library(tidyr)
})

# 1. FILES AND SETTINGS -------------------------------------------------------
project_dir <- path.expand("~/Documents/GitHub/reliable_info_bias")
fits_dir <- file.path(project_dir, "stan", "results", "fits", "exp11_unaware")
output_dir <- file.path(project_dir, "stan", "results", "learning_2channels_analysis")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

fit_files <- c(
  "Implicit Unaware Base Rate"    = "learning_2channels_unaware_exp11.rdata",
  "Implicit Aware Base Rate"      = "learning_2channels_aware_exp11.rdata",
  "Explicit Undirected Base Rate" = "learning_2channels_aware_exp12.rdata",
  "Explicit True Base Rate"       = "learning_2channels_truthful_exp13.rdata",
  "Explicit Deceptive Base Rate"  = "learning_2channels_deceptive_exp13.rdata"
)

group_cols <- c(
  "Implicit Unaware Base Rate"    = "#F4A3A3",
  "Implicit Aware Base Rate"      = "#8FD694",
  "Explicit Undirected Base Rate" = "#E69F00",
  "Explicit True Base Rate"       = "#1B7837",
  "Explicit Deceptive Base Rate"  = "#8B0000"
)

# Explicit fallback for fits containing only raw mu_pr[1:6].
# This order and transformation come from your earlier six-parameter model:
# [1] alpha, [2] beta, [3] lambda, [4] alpha0, [5] beta0, [6] delta.
# alpha and alpha0 = 6 * Phi_approx(raw); lambda and delta = Phi_approx(raw).
# If your .stan source uses another order or transform, set FALSE and inspect it.
ALLOW_DOCUMENTED_RAW_FALLBACK <- TRUE
SAVE_FIGURES <- TRUE
SEED <- 12345
set.seed(SEED)

parameter_names <- c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta",
                     "mu_alpha0", "mu_beta0")
parameter_labels <- c(mu_alpha = "Alpha", mu_beta = "Beta",
                      mu_lambda = "Lambda", mu_delta = "Delta",
                      mu_alpha0 = "Alpha0", mu_beta0 = "Beta0")
reference_values <- c(mu_alpha = 1, mu_beta = 0, mu_lambda = 0,
                      mu_delta = 1, mu_alpha0 = 1, mu_beta0 = 0)

# 2. LOAD SAVED CMDSTAN FITS --------------------------------------------------
load_fit <- function(path) {
  if (!file.exists(path)) stop("Missing fit: ", path)
  e <- new.env(parent = globalenv())
  names_loaded <- load(path, envir = e)
  fit_names <- names_loaded[vapply(names_loaded, function(nm)
    inherits(e[[nm]], "CmdStanMCMC"), logical(1))]
  if (length(fit_names) != 1) stop("Expected one CmdStanMCMC in: ", path)
  e[[fit_names]]
}

Phi_approx <- function(x) plogis(0.07056 * x^3 + 1.5976 * x)

extract_parameters <- function(fit, group) {
  available <- posterior::variables(fit$draws())
  if ("mu_eta" %in% available || "mu_rho" %in% available) {
    stop(group, ": fit appears to be an eta/instruction model, not original learning_2channels")
  }
  if (all(parameter_names %in% available)) {
    d <- as.data.frame(posterior::as_draws_matrix(
      fit$draws(variables = parameter_names)))
    message(group, ": using named transformed parameters")
  } else {
    raw_names <- paste0("mu_pr[", 1:6, "]")
    if (!ALLOW_DOCUMENTED_RAW_FALLBACK || !all(raw_names %in% available)) {
      stop(group, ": missing named parameters: ",
           paste(setdiff(parameter_names, available), collapse = ", "),
           ". Raw fallback unavailable; check the Stan source.")
    }
    message("CHECK MODEL ORDER: ", group,
            " using documented raw mu_pr[1:6] fallback")
    raw <- as.data.frame(posterior::as_draws_matrix(
      fit$draws(variables = raw_names)))
    d <- data.frame(
      mu_alpha  = 6 * Phi_approx(raw[["mu_pr[1]"]]),
      mu_beta   = raw[["mu_pr[2]"]],
      mu_lambda = Phi_approx(raw[["mu_pr[3]"]]),
      mu_alpha0 = 6 * Phi_approx(raw[["mu_pr[4]"]]),
      mu_beta0  = raw[["mu_pr[5]"]],
      mu_delta  = Phi_approx(raw[["mu_pr[6]"]])
    )
  }
  if (!all(is.finite(as.matrix(d[parameter_names]))))
    stop("Nonfinite posterior draws in ", group)
  if (any(d$mu_alpha <= 0 | d$mu_alpha >= 6) ||
      any(d$mu_alpha0 <= 0 | d$mu_alpha0 >= 6) ||
      any(d$mu_lambda < 0 | d$mu_lambda > 1))
    warning("Unexpected parameter range in ", group, "; verify transforms")
  d$group <- group
  d
}

fits <- setNames(lapply(unname(fit_files), function(f)
  load_fit(file.path(fits_dir, f))), names(fit_files))

all_draws <- dplyr::bind_rows(lapply(names(fits), function(g)
  extract_parameters(fits[[g]], g)))
all_draws$group <- factor(all_draws$group, levels = names(fit_files))
long <- tidyr::pivot_longer(all_draws, cols = all_of(parameter_names),
                            names_to = "parameter", values_to = "value")
long$parameter <- factor(long$parameter, levels = parameter_names)

# 3. POSTERIOR STATS AND GROUP CONTRASTS -------------------------------------
posterior_stats <- long %>%
  group_by(group, parameter) %>%
  summarise(mean = mean(value), median = median(value), sd = sd(value),
            lower95 = unname(quantile(value, .025)),
            upper95 = unname(quantile(value, .975)), .groups = "drop") %>%
  mutate(reference = unname(reference_values[as.character(parameter)]),
         Pr_above_reference = NA_real_, Pr_below_reference = NA_real_)

reference_probs <- long %>%
  mutate(reference = unname(reference_values[as.character(parameter)])) %>%
  group_by(group, parameter) %>%
  summarise(Pr_above_reference = mean(value > reference),
            Pr_below_reference = mean(value < reference), .groups = "drop")
posterior_stats <- posterior_stats %>%
  select(-Pr_above_reference, -Pr_below_reference) %>%
  left_join(reference_probs, by = c("group", "parameter"))

# Independent model fits: random pairings approximate the posterior difference.
contrasts <- list()
for (par in parameter_names) {
  for (pair in combn(names(fit_files), 2, simplify = FALSE)) {
    a <- all_draws[all_draws$group == pair[1], par, drop = TRUE]
    b <- all_draws[all_draws$group == pair[2], par, drop = TRUE]
    n <- min(length(a), length(b))
    diff <- sample(a, n) - sample(b, n)
    contrasts[[length(contrasts) + 1]] <- data.frame(
      parameter = par, group_1 = pair[1], group_2 = pair[2],
      mean_difference = mean(diff),
      lower95 = unname(quantile(diff, .025)),
      upper95 = unname(quantile(diff, .975)),
      Pr_group1_greater = mean(diff > 0),
      interval_excludes_zero = quantile(diff, .025) > 0 ||
        quantile(diff, .975) < 0
    )
  }
}
contrasts <- bind_rows(contrasts)
write.csv(posterior_stats, file.path(output_dir, "posterior_summaries.csv"), row.names = FALSE)
write.csv(contrasts, file.path(output_dir, "group_posterior_contrasts.csv"), row.names = FALSE)

cat("\nGROUP POSTERIOR SUMMARIES\n")
print(as.data.frame(posterior_stats), row.names = FALSE)
cat("\nCONTRASTS (95% INTERVAL EXCLUDES ZERO)\n")
print(as.data.frame(dplyr::filter(contrasts, interval_excludes_zero)),
      row.names = FALSE)

# 4. COMMON FIGURE STYLE -----------------------------------------------------
fig_theme <- theme_bw(base_size = 14) +
  theme(panel.grid.minor = element_blank(),
        axis.title = element_text(face = "bold", size = 15),
        plot.title = element_text(face = "bold", size = 17),
        legend.position = "bottom", legend.title = element_blank(),
        legend.text = element_text(size = 10))

save_figure <- function(p, name, width = 10, height = 6) {
  print(p)
  if (SAVE_FIGURES) {
    ggsave(file.path(output_dir, paste0(name, ".png")), p,
           width = width, height = height, dpi = 300)
    ggsave(file.path(output_dir, paste0(name, ".pdf")), p,
           width = width, height = height)
  }
}

# 5. ALPHA / BETA HISTOGRAMS AND RELIABILITY DISTORTION -----------------------
p_alpha_beta <- long %>%
  filter(parameter %in% c("mu_alpha", "mu_beta")) %>%
  ggplot(aes(x = value, fill = group, colour = group)) +
  geom_histogram(aes(y = after_stat(density)), bins = 60,
                 position = "identity", alpha = .35, linewidth = .2) +
  geom_vline(data = data.frame(parameter = factor(c("mu_alpha", "mu_beta"),
                                                  levels = parameter_names),
                               x = c(1, 0)),
             aes(xintercept = x), inherit.aes = FALSE,
             colour = "red", linewidth = .8) +
  facet_wrap(~parameter, scales = "free", nrow = 1,
             labeller = as_labeller(c(mu_alpha = "Alpha", mu_beta = "Beta"))) +
  scale_fill_manual(values = group_cols) +
  scale_colour_manual(values = group_cols) +
  labs(title = "Reliability transformation parameters",
       x = "Posterior value", y = "Density") + fig_theme
save_figure(p_alpha_beta, "01_alpha_beta_posteriors", 11, 5.5)

# Logistic-logit mapping, for stated source reliability.
distort <- function(p, alpha, beta) plogis(alpha * qlogis(p) + beta)
curve_summary <- function(df, param_a, param_b, grid) {
  bind_rows(lapply(grid, function(p) {
    y <- 100 * distort(p, df[[param_a]], df[[param_b]])
    data.frame(x = 100 * p, mean = mean(y),
               lower95 = unname(quantile(y, .025)),
               upper95 = unname(quantile(y, .975)))
  }))
}
reliability_grid <- seq(.005, .995, length.out = 200)
reliability_curves <- bind_rows(lapply(names(fit_files), function(g) {
  x <- curve_summary(all_draws[all_draws$group == g, ],
                     "mu_alpha", "mu_beta", reliability_grid)
  x$group <- g
  x
}))
reliability_dots <- bind_rows(lapply(names(fit_files), function(g) {
  x <- curve_summary(all_draws[all_draws$group == g, ],
                     "mu_alpha", "mu_beta", c(.50, .55, .65))
  x$group <- g
  x
}))

p_reliability <- ggplot(reliability_curves,
                        aes(x, mean, colour = group, fill = group)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
  geom_ribbon(aes(ymin = lower95, ymax = upper95),
              alpha = .12, colour = NA) +
  geom_line(linewidth = 1.15) +
  geom_errorbar(data = reliability_dots,
                aes(ymin = lower95, ymax = upper95), width = 0,
                linewidth = .6) +
  geom_point(data = reliability_dots, shape = 21, colour = "black", size = 2.9) +
  scale_colour_manual(values = group_cols) +
  scale_fill_manual(values = group_cols) +
  coord_fixed(xlim = c(0,100), ylim = c(0,100), expand = FALSE) +
  labs(title = "Reliability distortion", x = "Stated reliability (%)",
       y = "Distorted reliability (%)") + fig_theme
save_figure(p_reliability, "02_reliability_distortion", 9, 7)

# 6. LAMBDA POSTERIOR + SIX-POSITION WEIGHTS ----------------------------------
p_lambda <- filter(long, parameter == "mu_lambda") %>%
  ggplot(aes(value, fill = group, colour = group)) +
  geom_histogram(aes(y = after_stat(density)), bins = 60,
                 position = "identity", alpha = .4, linewidth = .2) +
  geom_vline(xintercept = 0, colour = "red") +
  scale_fill_manual(values = group_cols) +
  scale_colour_manual(values = group_cols) +
  labs(title = "Recency parameter (Lambda)", x = "Lambda", y = "Density") +
  fig_theme
save_figure(p_lambda, "03_lambda_posterior", 9, 5)

weight_data <- bind_rows(lapply(names(fit_files), function(g) {
  d <- all_draws[all_draws$group == g, ]
  bind_rows(lapply(1:6, function(pos) {
    w <- exp(d$mu_lambda * (pos - 6))
    data.frame(group = g, position = pos, mean = mean(w),
               lower95 = unname(quantile(w, .025)),
               upper95 = unname(quantile(w, .975)))
  }))
}))
p_weights <- ggplot(weight_data, aes(position, mean,
                                     colour = group, fill = group)) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey40") +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.8) +
  geom_errorbar(aes(ymin = lower95, ymax = upper95), width = .09) +
  scale_x_continuous(breaks = 1:6) +
  scale_colour_manual(values = group_cols) +
  scale_fill_manual(values = group_cols) +
  labs(title = "Sequential weighting", x = "Sequence position",
       y = "Weight relative to sample 6") + fig_theme
save_figure(p_weights, "04_sequential_weights", 9, 6)

# 7. DELTA FEEDBACK-UPDATING POSTERIOR ----------------------------------------
# Use a boxplot of GROUP-LEVEL POSTERIOR DRAWS, not subject estimates.
# The line at delta = 1 is the Bayesian retention benchmark in this model.
p_delta <- filter(long, parameter == "mu_delta") %>%
  ggplot(aes(group, value, fill = group)) +
  geom_hline(yintercept = 1, colour = "red", linetype = "dashed") +
  geom_boxplot(width = .65, outlier.shape = NA, colour = "black", alpha = .9) +
  scale_fill_manual(values = group_cols, guide = "none") +
  scale_x_discrete(labels = c("Implicit\nUnaware", "Implicit\nAware",
                              "Explicit\nUndirected", "Explicit\nTrue",
                              "Explicit\nDeceptive")) +
  labs(title = "Feedback updating (Delta)", x = NULL,
       y = "Group-level posterior value") +
  fig_theme + theme(axis.text.x = element_text(size = 10))
save_figure(p_delta, "05_delta_posterior", 10, 6)

# 8. ALPHA0 / BETA0 POSTERIORS + PRIOR DISTORTION -----------------------------
p_alpha0_beta0 <- filter(long, parameter %in% c("mu_alpha0", "mu_beta0")) %>%
  ggplot(aes(value, fill = group, colour = group)) +
  geom_density(alpha = .2, linewidth = .9) +
  geom_vline(data = data.frame(parameter = factor(c("mu_alpha0", "mu_beta0"),
                                                  levels = parameter_names),
                               x = c(1, 0)),
             aes(xintercept = x), inherit.aes = FALSE,
             linetype = "dashed", colour = "black") +
  facet_wrap(~parameter, scales = "free_x", nrow = 1,
             labeller = as_labeller(c(mu_alpha0 = "Alpha0", mu_beta0 = "Beta0"))) +
  scale_fill_manual(values = group_cols) +
  scale_colour_manual(values = group_cols) +
  labs(title = "Prior transformation parameters",
       x = "Posterior value", y = "Density") + fig_theme
save_figure(p_alpha0_beta0, "06_alpha0_beta0_posteriors", 11, 5.5)

prior_grid <- seq(.005, .995, length.out = 200)
prior_curves <- bind_rows(lapply(names(fit_files), function(g) {
  x <- curve_summary(all_draws[all_draws$group == g, ],
                     "mu_alpha0", "mu_beta0", prior_grid)
  x$group <- g
  x
}))

p_prior <- ggplot(prior_curves, aes(x, mean, colour = group, fill = group)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_ribbon(aes(ymin = lower95, ymax = upper95),
              alpha = .12, colour = NA) +
  geom_line(linewidth = 1.2) +
  scale_colour_manual(values = group_cols) +
  scale_fill_manual(values = group_cols) +
  coord_fixed(xlim = c(0,100), ylim = c(0,100), expand = FALSE) +
  labs(title = "Prior-belief distortion",
       subtitle = "Posterior mean and pointwise 95% credible interval",
       x = "Learned prior belief of Blue (%)",
       y = "Transformed prior belief of Blue (%)") + fig_theme
save_figure(p_prior, "07_prior_belief_distortion", 9, 7)

# 9. OPTIONAL COMBINED FIGURE PDF AND PRINT-READY WRITEUP ----------------------
# This plain text report uses the ACTUAL posterior summaries, not older slide values.
report_file <- file.path(output_dir, "results_for_slides.txt")
con <- file(report_file, open = "wt")
for (g in names(fit_files)) {
  cat("\n", g, "\n", file = con)
  tab <- posterior_stats[posterior_stats$group == g, ]
  for (j in seq_len(nrow(tab))) {
    cat(sprintf("%s: mean %.3f, 95%% CrI [%.3f, %.3f], Pr(> reference %.2f)=%.3f\n",
                tab$parameter[j], tab$mean[j], tab$lower95[j],
                tab$upper95[j], tab$reference[j],
                tab$Pr_above_reference[j]), file = con)
  }
}
close(con)

cat("\nAnalysis complete. Files in:\n", normalizePath(output_dir), "\n")
cat("NOTE: check the original .stan file before relying on raw mu_pr fallback.\n")

