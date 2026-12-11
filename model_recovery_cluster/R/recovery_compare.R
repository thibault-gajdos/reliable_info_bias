## Model recovery, summary of all jobs of one study.
## Run from model_recovery_cluster/, after the jobs:
##   Rscript R/recovery_compare.R --study=A [--n_reps=10]
## Reads results/<study>/{loo,summary,truth}/ and writes results/<study>/compare/:
##   recovery_by_dataset.csv  one row per data set: winner, ELPD differences,
##                            class (retrieved / tie / misattributed), convergence
##   confusion.csv            Pr(selected model | generating model), highest ELPD
##   inversion.csv            Pr(generating model | selected model)
##   classes.csv              retrieved / tie / misattributed, by generating model
##   parameter_recovery.csv   true and recovered values (generating = fitted model)
##   recovery.pdf             confusion and inversion matrices, classes, parameter
##                            recovery (population and subjects)
## A data set is excluded if one of its fits has max R-hat >= 1.1 or 50
## divergences or more (criterion of Ota et al. 2026), or if a fit is missing.
## Classes, for the generating model g:
##   retrieved      g has the highest ELPD, more than 2 SE above the second
##   tie            g is within 2 SE of the highest ELPD (best or not)
##   misattributed  another model is more than 2 SE above g

suppressMessages({
  library(loo)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})
source("R/recovery_setup.R")

opt <- parse_args(list(study = "A", n_reps = 10))
study <- opt$study
S <- studies[[study]]
models <- S$models
base <- file.path("results", study)
out <- file.path(base, "compare")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
jobs <- job_grid(study, opt$n_reps)

##################################################
## ONE ROW PER DATA SET
##################################################

rows <- list(); par_rows <- list()
for (j in seq_len(nrow(jobs))) {
  job <- jobs[j, ]
  name <- job_name(study, job$generating, job$combo, job$rep)
  lf <- file.path(base, "loo", paste0(name, "_fitted-", models, ".rds"))
  sf <- file.path(base, "summary", paste0(name, "_fitted-", models, ".rds"))
  tf <- file.path(base, "truth", paste0(name, ".rds"))
  if (!all(file.exists(c(lf, sf, tf)))) {
    rows[[j]] <- data.frame(job, complete = FALSE)
    next
  }
  L <- setNames(lapply(lf, readRDS), models)
  Sm <- setNames(lapply(sf, readRDS), models)
  conv_ok <- sapply(Sm, function(x) x$max_rhat < 1.1 && x$divergences < 50)

  cmp <- loo_compare(L)
  winner <- rownames(cmp)[1]
  ## ELPD difference of each model with the true model, and its SE
  ll <- sapply(L, function(x) x$pointwise[, "elpd_loo"])
  d_true <- ll - ll[, job$generating]
  diff <- colSums(d_true)
  se <- sqrt(nrow(ll)) * apply(d_true, 2, sd)
  best_other <- setdiff(models, job$generating)[which.max(diff[setdiff(models, job$generating)])]
  gap <- diff[best_other]   # > 0: another model beats the true one
  gap_se <- se[best_other]
  class <- if (-gap > 2 * gap_se) "retrieved" else if (gap > 2 * gap_se) "misattributed" else "tie"

  rows[[j]] <- data.frame(job, complete = TRUE, converged = all(conv_ok),
                          winner = winner, correct = winner == job$generating,
                          best_other = best_other, elpd_gap = gap, elpd_gap_se = gap_se,
                          class = class,
                          max_rhat = max(sapply(Sm, `[[`, "max_rhat")),
                          divergences = sum(sapply(Sm, `[[`, "divergences")),
                          minutes = sum(sapply(Sm, `[[`, "minutes")))

  ## Parameter recovery: the generating model fitted to its own data
  tr <- readRDS(tf); own <- Sm[[job$generating]]
  for (q in c("alpha", "beta", "lambda", free_params(job$generating))) {
    rv <- own$subjects[[q]][, "median"]
    par_rows[[length(par_rows) + 1]] <- data.frame(
      job_id = job$job_id, generating = job$generating, combo = job$combo, rep = job$rep,
      parameter = q, level = c("population", rep("subject", length(rv))),
      true = c(if (q %in% names(tr$population)) tr$population[[q]] else NA, tr$subjects[[q]]),
      recovered = c(own$population[paste0("mu_", q), "median"], rv),
      converged = all(conv_ok))
  }
  if (all(c("alpha0", "kappa") %in% free_params(job$generating))) {
    for (q in c("alpha0_over_alpha", "alpha0_kappa")) {
      tv <- if (q == "alpha0_over_alpha") tr$subjects$alpha0 / tr$subjects$alpha else tr$subjects$alpha0 * tr$subjects$kappa
      par_rows[[length(par_rows) + 1]] <- data.frame(
        job_id = job$job_id, generating = job$generating, combo = job$combo, rep = job$rep,
        parameter = q, level = "subject", true = tv,
        recovered = own$subjects[[q]][, "median"], converged = all(conv_ok))
    }
  }
}
res <- bind_rows(rows)
pars <- bind_rows(par_rows)
write.csv(res, file.path(out, "recovery_by_dataset.csv"), row.names = FALSE)
write.csv(pars, file.path(out, "parameter_recovery.csv"), row.names = FALSE)

cat("Data sets:", nrow(res), "| complete:", sum(res$complete),
    "| complete and converged:", sum(res$complete & res$converged, na.rm = TRUE), "\n")
ok <- res %>% filter(complete, converged)
if (nrow(ok) == 0) stop("No complete and converged data set.")

##################################################
## CONFUSION AND INVERSION MATRICES (highest ELPD)
##################################################

ok <- ok %>% mutate(generating = factor(generating, levels = models), winner = factor(winner, levels = models))
counts <- table(generating = ok$generating, selected = ok$winner)
confusion <- prop.table(counts, 1)
inversion <- prop.table(counts, 2)
write.csv(as.data.frame.matrix(confusion), file.path(out, "confusion.csv"))
write.csv(as.data.frame.matrix(inversion), file.path(out, "inversion.csv"))
cat("\nConfusion matrix, Pr(selected | generating):\n"); print(round(confusion, 2))
cat("\nInversion matrix, Pr(generating | selected):\n"); print(round(inversion, 2))
cat(sprintf("\nOverall accuracy: %.1f%%\n", 100 * mean(ok$correct)))

classes <- ok %>% count(generating, class) %>% group_by(generating) %>%
  mutate(proportion = n / sum(n)) %>% ungroup() %>%
  complete(generating, class = c("retrieved", "tie", "misattributed"), fill = list(n = 0, proportion = 0))
write.csv(classes, file.path(out, "classes.csv"), row.names = FALSE)
cat("\nClasses (retrieved / tie / misattributed):\n")
print(classes %>% select(-n) %>% pivot_wider(names_from = class, values_from = proportion), width = Inf)

##################################################
## FIGURES
##################################################

th <- theme_bw(base_size = 12) + theme(axis.text.x = element_text(angle = 30, hjust = 1),
                                       panel.grid = element_blank())
mat_plot <- function(m, title, high) {
  d <- as.data.frame(as.table(m)); names(d) <- c("generating", "selected", "p")
  ggplot(d, aes(selected, generating, fill = p)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", p)), size = 4) +
    scale_fill_gradient(low = "white", high = high, limits = c(0, 1)) +
    scale_y_discrete(limits = rev(models)) +
    labs(title = title, x = "Selected model (highest ELPD)", y = "Generating model", fill = NULL) + th
}
pdf(file.path(out, "recovery.pdf"), width = 9, height = 7)
print(mat_plot(confusion, sprintf("Study %s: Pr(selected | generating), %d data sets", study, nrow(ok)), "#2171b5"))
print(mat_plot(inversion, sprintf("Study %s: Pr(generating | selected)", study), "#238b45"))
print(ggplot(classes, aes(generating, proportion, fill = factor(class, levels = c("misattributed", "tie", "retrieved")))) +
        geom_col() + scale_fill_manual(values = c("#de2d26", "grey70", "#3182bd")) +
        labs(x = "Generating model", y = "Proportion of data sets", fill = NULL,
             title = "Retrieved: best by more than 2 SE; tie: within 2 SE of the best") + th)
pp <- pars %>% filter(converged)
for (lev in c("population", "subject")) {
  d <- pp %>% filter(level == lev, !is.na(true))
  if (nrow(d) == 0) next
  logs <- c("alpha", "alpha0", "kappa", "alpha0_over_alpha", "alpha0_kappa")
  islog <- d$parameter %in% logs
  d$true[islog] <- log(d$true[islog]); d$recovered[islog] <- log(d$recovered[islog])
  d <- d %>% mutate(
                    parameter = ifelse(parameter %in% logs, paste0("log ", parameter), parameter))
  print(ggplot(d, aes(true, recovered)) + geom_point(alpha = if (lev == "subject") 0.15 else 0.6, size = 1) +
          geom_abline(linetype = "dashed") + geom_smooth(method = "lm", se = FALSE, colour = "red", linewidth = 0.6) +
          facet_wrap(~ parameter, scales = "free") +
          labs(title = sprintf("Study %s: parameter recovery (%s level), generating model fitted to its own data", study, lev),
               x = "True value", y = "Posterior median") + theme_bw(base_size = 11))
}
dev.off()
cat("\nOutputs written to", out, "\n")
