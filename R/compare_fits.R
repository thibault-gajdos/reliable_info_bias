## Compare the models fitted to each experiment.
## Run from the project root, after R/fit_model.R (and R/analyse_fit.R for the
## bias table):
##   Rscript R/compare_fits.R [experiment ...]
## Default experiments: exp11 exp12 exp13. Every model with a LOO file in
## results/loo/<experiment>/ is included.
## Outputs: results/comparison/
##   loo_comparison.txt   LOO of each model and differences with the best model,
##                        within each experiment
##   loo_comparison.csv   the same, as one table
##   constant_bias.csv    the table of section 7 of analyse_fit.R (K by label,
##                        I and F) for every analysed model

suppressMessages({
  library(tidyverse)
  library(loo)
})

stopifnot(dir.exists("stan"), dir.exists("data"))  # must run from the project root

args <- commandArgs(trailingOnly = TRUE)
experiments <- if (length(args) >= 1) args else c("exp11", "exp12", "exp13")
out_dir <- "results/comparison"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
model_order <- c("no_bias", "constant_bias", "ideal_learner",
                 "distortion", "learning", "distortion_learning",
                 "offset", "prior", "distortion_offset", "distortion_prior",
                 "offset_learning", "prior_learning",
                 "distortion_offset_learning", "distortion_prior_learning",
                 "distortion_learning_forgetting", "distortion_offset_learning_forgetting",
                 "distortion_learning_smooth", "offset_learning_smooth", "prior_learning_smooth",
                 "distortion_learning_labels", "offset_learning_labels")

##################################################
## 1. LOO WITHIN EACH EXPERIMENT
##################################################

loo_tab <- list()
sink(file.path(out_dir, "loo_comparison.txt"), split = TRUE)
for (e in experiments) {
  f <- list.files(file.path("results/loo", e), pattern = "\\.rdata$")
  if (length(f) == 0) next
  L <- map(f, function(x) { env <- new.env(); load(file.path("results/loo", e, x), envir = env); env$loo_result })
  names(L) <- sub("\\.rdata$", "", f)
  L <- L[order(match(names(L), model_order))]
  tab <- tibble(experiment = e, model = names(L),
                elpd_loo = map_dbl(L, ~ .x$estimates["elpd_loo", 1]),
                se = map_dbl(L, ~ .x$estimates["elpd_loo", 2]),
                p_loo = map_dbl(L, ~ .x$estimates["p_loo", 1]),
                max_pareto_k = map_dbl(L, ~ max(.x$diagnostics$pareto_k)))
  cat("=====", e, "\n")
  print(tab, width = Inf)
  if (length(L) >= 2) {
    cmp <- loo_compare(L)
    print(cmp, simplify = TRUE, digits = 1)
    tab <- tab %>% left_join(tibble(model = rownames(cmp),
                                    elpd_diff = cmp[, "elpd_diff"], se_diff = cmp[, "se_diff"]),
                             by = "model")
  }
  loo_tab[[e]] <- tab
  cat("\n")
}
sink()
write_csv(bind_rows(loo_tab), file.path(out_dir, "loo_comparison.csv"))

##################################################
## 2. CONSTANT BIAS ACROSS MODELS
##################################################

bias <- map_dfr(experiments, function(e) map_dfr(model_order, function(m) {
  f <- file.path("results/analysis", e, m, "constant_bias_by_label.csv")
  if (file.exists(f)) read_csv(f, show_col_types = FALSE) %>% mutate(experiment = e, model = m, .before = 1)
}))
if (nrow(bias) > 0) {
  write_csv(bias, file.path(out_dir, "constant_bias.csv"))
  print(bias, n = Inf, width = Inf)
}

cat("Outputs written to", out_dir, "\n")
