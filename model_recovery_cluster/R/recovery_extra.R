## Model recovery, additional analyses of one study (complements R/recovery_compare.R).
## Run from model_recovery_cluster/, after the jobs:
##   Rscript R/recovery_extra.R --study=A [--n_reps=10]
##   Rscript R/recovery_extra.R --study=A --plots_only=yes   (figures from the CSV files)
## Reads results/<study>/{loo,summary,truth}/ and the LOO of the real data
## (../results/loo/<experiment>/<model>.rdata; study A: Exp 12, study B: Exp 13).
## Writes, in results/<study>/compare/ (beside the outputs of R/recovery_compare.R):
##   extra_pairwise.csv one row per complete data set: true population values,
##                      convergence, winner, and the ELPD difference of selected
##                      pairs of models with its SE
##   extra_fits.csv     one row per fit: ELPD, convergence, population medians
##   extra_real.csv     the same ELPD differences on the real data
##   extra_gaps_by_combo.csv  mean ELPD differences by generating model and combination
##   extra_calibration.csv  by generating model and pair: proportion of data sets with
##                      an ELPD difference at least as large as on the real data
##   extra_recovery_population.csv  true and recovered population medians of the
##                      base-rate parameters (generating model fitted to its data)
##   extra_gaps.png, extra_gaps_grid.png (study A), extra_recovery.png
## Pairs of models: A, DL-D, DL-L, DL-S; B, DOL-DO, OL-DO, OL-O, OL-PL, DOL-DPL.
## A data set is used if all its fits exist and converged (max R-hat < 1.1 and
## fewer than 50 divergences), as in R/recovery_compare.R.

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})
source("R/recovery_setup.R")

opt <- parse_args(list(study = "A", n_reps = 10, plots_only = "no"))
study <- opt$study
S <- studies[[study]]
models <- S$models
base <- file.path("results", study)
out <- file.path(base, "compare")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

abbrev <- c(ideal_learner = "IL", distortion = "D", learning = "L", distortion_learning = "DL",
            distortion_learning_smooth = "S", offset = "O", distortion_offset = "DO",
            offset_learning = "OL", prior_learning = "PL", distortion_offset_learning = "DOL",
            distortion_prior_learning = "DPL")
full <- setNames(names(abbrev), abbrev)
pairs <- list(A = list(c("DL", "D"), c("DL", "L"), c("DL", "S")),
              B = list(c("DOL", "DO"), c("OL", "DO"), c("OL", "O"), c("OL", "PL"), c("DOL", "DPL")))[[study]]
pair_names <- sapply(pairs, paste, collapse = "-")
experiment <- c(A = "exp12", B = "exp13")[[study]]
pop_names <- c("alpha", "beta", "lambda", "alpha0", "beta0", "kappa", "V0")

## Grid value (centre of the simulation) of a base-rate parameter, or its default
grid_value <- function(gen, combo, q) {
  g <- model_grid(study, gen)
  if (q %in% names(g)) g[combo, q] else c(alpha0 = 1, beta0 = 0, kappa = 1, V0 = 0.5)[[q]]
}
## Base-rate parameters shown for a model: the free ones, and alpha0 * kappa if both are free
shown_params <- function(gen) {
  fp <- free_params(gen)
  c(fp, if (all(c("alpha0", "kappa") %in% fp)) "alpha0_kappa")
}

## ELPD difference of a - b (pointwise ELPD vectors) and its SE
elpd_diff <- function(ea, eb) { d <- ea - eb; c(sum(d), sqrt(length(d)) * sd(d)) }

##################################################
## EXTRACTION
##################################################

if (opt$plots_only != "yes") {
  jobs <- job_grid(study, opt$n_reps)
  rows <- list(); fit_rows <- list()
  for (j in seq_len(nrow(jobs))) {
    job <- jobs[j, ]
    name <- job_name(study, job$generating, job$combo, job$rep)
    lf <- file.path(base, "loo", paste0(name, "_fitted-", models, ".rds"))
    sf <- file.path(base, "summary", paste0(name, "_fitted-", models, ".rds"))
    tf <- file.path(base, "truth", paste0(name, ".rds"))
    if (!all(file.exists(c(lf, sf, tf)))) next
    ll <- sapply(lf, function(f) readRDS(f)$pointwise[, "elpd_loo"])
    colnames(ll) <- abbrev[models]
    Sm <- setNames(lapply(sf, readRDS), models)
    for (m in models) {
      pop <- Sm[[m]]$population
      fit_rows[[length(fit_rows) + 1]] <- data.frame(
        dataset = name, fitted = m, elpd = sum(ll[, abbrev[[m]]]),
        max_rhat = Sm[[m]]$max_rhat, divergences = Sm[[m]]$divergences,
        minutes = Sm[[m]]$minutes, t(setNames(pop[, "median"], paste0("est_", rownames(pop)))),
        check.names = FALSE)
    }
    tr <- readRDS(tf)$population
    r <- data.frame(dataset = name, job, t(setNames(as.numeric(tr), pop_names)),
                    conv = all(sapply(Sm, function(x) x$max_rhat < 1.1 && x$divergences < 50)),
                    winner = colnames(ll)[which.max(colSums(ll))], check.names = FALSE)
    for (p in pairs) {
      d <- elpd_diff(ll[, p[1]], ll[, p[2]])
      r[[paste(p, collapse = "-")]] <- d[1]; r[[paste0(paste(p, collapse = "-"), "_se")]] <- d[2]
    }
    rows[[length(rows) + 1]] <- r
  }
  write.csv(bind_rows(rows), file.path(out, "extra_pairwise.csv"), row.names = FALSE)
  write.csv(bind_rows(fit_rows), file.path(out, "extra_fits.csv"), row.names = FALSE)

  ## Real data
  real_loo <- function(m) {
    e <- new.env(); load(file.path("..", "results", "loo", experiment, paste0(full[[m]], ".rdata")), envir = e)
    x <- Filter(function(o) inherits(o, "loo"), mget(ls(e), envir = e))[[1]]
    x$pointwise[, "elpd_loo"]
  }
  real <- bind_rows(lapply(pairs, function(p) {
    d <- elpd_diff(real_loo(p[1]), real_loo(p[2]))
    data.frame(pair = paste(p, collapse = "-"), diff = d[1], se = d[2])
  }))
  write.csv(real, file.path(out, "extra_real.csv"), row.names = FALSE)
}

P <- read.csv(file.path(out, "extra_pairwise.csv"), check.names = FALSE)
fits <- read.csv(file.path(out, "extra_fits.csv"), check.names = FALSE)
real <- read.csv(file.path(out, "extra_real.csv"))
cat("Complete data sets:", nrow(P), "| converged:", sum(P$conv), "\n")
P <- P %>% filter(conv) %>% mutate(gen = factor(abbrev[generating], levels = abbrev[models]))

##################################################
## TABLES
##################################################

long <- P %>% select(dataset, generating, gen, combo, rep, alpha0, kappa, beta0, V0, all_of(pair_names)) %>%
  pivot_longer(all_of(pair_names), names_to = "pair", values_to = "diff") %>%
  mutate(pair = factor(pair, levels = pair_names))

gaps <- long %>% group_by(generating, combo, pair) %>%
  summarise(alpha0 = median(alpha0), kappa = median(kappa), beta0 = median(beta0), V0 = median(V0),
            n = n(), mean_diff = mean(diff), .groups = "drop") %>%
  pivot_wider(names_from = pair, values_from = mean_diff)
write.csv(gaps, file.path(out, "extra_gaps_by_combo.csv"), row.names = FALSE)

calib <- long %>% left_join(real %>% rename(real = diff, real_se = se), by = "pair") %>%
  group_by(generating, pair, real) %>%
  summarise(n = n(), median_diff = median(diff), p_at_least_real = mean(diff >= real), .groups = "drop")
write.csv(calib, file.path(out, "extra_calibration.csv"), row.names = FALSE)
cat("\nReal data (", experiment, "):\n", sep = ""); print(real)
cat("\nProportion of simulated data sets with a difference at least as large as the real one:\n")
print(calib %>% select(generating, pair, n, median_diff, p_at_least_real) %>%
        pivot_wider(names_from = pair, values_from = c(median_diff, p_at_least_real)) %>%
        as.data.frame(), digits = 2)

## Parameter recovery, population level: free base-rate parameters of the
## generating model (and alpha0 * kappa if both are free), recovered by the
## generating model
rec <- fits %>% inner_join(P %>% select(dataset, generating, combo, alpha0, kappa, beta0, V0), by = "dataset") %>%
  filter(fitted == generating) %>%
  mutate(alpha0_kappa = alpha0 * kappa) %>%
  pivot_longer(c(alpha0, kappa, beta0, V0, alpha0_kappa), names_to = "parameter", values_to = "true") %>%
  mutate(recovered = case_when(parameter == "alpha0" ~ est_mu_alpha0, parameter == "kappa" ~ est_mu_kappa,
                               parameter == "beta0" ~ est_mu_beta0, parameter == "V0" ~ est_mu_V0,
                               parameter == "alpha0_kappa" ~ est_alpha0_kappa)) %>%
  group_by(generating) %>% filter(parameter %in% shown_params(first(generating))) %>% ungroup() %>%
  select(dataset, generating, combo, parameter, true, recovered)
rec$kappa_grid <- mapply(grid_value, rec$generating, rec$combo, "kappa")
write.csv(rec, file.path(out, "extra_recovery_population.csv"), row.names = FALSE)

##################################################
## FIGURES
##################################################

th <- theme_bw(base_size = 11) + theme(panel.grid.minor = element_blank(), strip.background = element_blank(),
                                       strip.text = element_text(face = "bold"))

## ELPD differences by generating model, against the real value (dashed line)
g1 <- ggplot(long, aes(gen, diff)) +
  geom_hline(yintercept = 0, colour = "grey60") +
  geom_hline(data = real %>% mutate(pair = factor(pair, levels = pair_names)), aes(yintercept = diff),
             linetype = "dashed", colour = "firebrick") +
  geom_jitter(aes(colour = alpha0), width = 0.2, height = 0, size = 1.3, alpha = 0.8) +
  facet_wrap(~ pair, nrow = 1) +
  scale_y_continuous(trans = scales::pseudo_log_trans(sigma = 1), breaks = c(-100, -10, -3, 0, 3, 10, 100)) +
  scale_colour_viridis_c(trans = "log10", name = expression("true " * alpha[0])) +
  labs(x = "Generating model", y = "ELPD difference (pseudo-log scale)",
       title = sprintf("Study %s: ELPD differences of selected pairs, one point per data set (n = %d)", study, nrow(P)),
       subtitle = sprintf("Dashed red line: the same difference on the real data (%s)", experiment)) + th
ggsave(file.path(out, "extra_gaps.png"), g1, width = 3 + 2.6 * length(pairs), height = 4.2, dpi = 200)

## Study A: mean ELPD difference over the grid of alpha0 and kappa
if (study == "A") {
  gg <- long %>% filter(generating %in% c("distortion_learning", "distortion_learning_smooth")) %>%
    group_by(generating, gen, combo, pair) %>%
    summarise(mean_diff = mean(diff), .groups = "drop") %>%
    mutate(a0 = factor(mapply(grid_value, generating, combo, "alpha0")),
           k = factor(mapply(grid_value, generating, combo, "kappa")))
  g2 <- ggplot(gg, aes(k, a0, fill = mean_diff)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.1f", mean_diff)), size = 3) +
    facet_grid(gen ~ pair) +
    scale_fill_gradient2(low = "steelblue", mid = "white", high = "firebrick", midpoint = 0,
                         trans = scales::pseudo_log_trans(sigma = 1), breaks = c(-10, -1, 0, 1, 10, 100),
                         name = "mean\ndifference") +
    labs(x = expression("true " * kappa), y = expression("true " * alpha[0]),
         title = "Study A: mean ELPD difference over the grid (10 data sets per cell)",
         subtitle = sprintf("Real data (%s): %s", experiment,
                            paste(sprintf("%s %+.1f ± %.1f", real$pair, real$diff, real$se), collapse = ", "))) + th
  ggsave(file.path(out, "extra_gaps_grid.png"), g2, width = 10, height = 5.5, dpi = 200)
}

## Population parameter recovery
rp <- rec %>% mutate(log_scale = parameter %in% c("alpha0", "kappa", "alpha0_kappa"),
                     t = ifelse(log_scale, log10(true), true), r = ifelse(log_scale, log10(recovered), recovered),
                     panel = paste0(abbrev[generating], ": ", ifelse(log_scale, paste0("log10 ", parameter), parameter)))
if (nrow(rp) > 0) {
  g3 <- ggplot(rp, aes(t, r)) + geom_abline(colour = "grey60") +
    geom_point(aes(colour = factor(kappa_grid)), size = 1.3, alpha = 0.8) +
    facet_wrap(~ panel, scales = "free") +
    scale_colour_viridis_d(name = expression(kappa * " (grid)")) +
    labs(x = "True population median", y = "Recovered population median (posterior median)",
         title = sprintf("Study %s: recovery of the base-rate parameters (generating model fitted to its own data)", study)) + th
  ggsave(file.path(out, "extra_recovery.png"), g3, width = 11, height = 7.5, dpi = 200)
}
cat("\nWritten in", out, "\n")
