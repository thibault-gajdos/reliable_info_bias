library(cmdstanr)
library(loo)

setwd("/data/home/bty615/Apocrita_exp12")

model_name <- "learning_2channel_instr"
fit_dir <- "results/fits/exp12_undirected"
loo_dir <- "results/loo/exp12_undirected"

dir.create(loo_dir, recursive = TRUE, showWarnings = FALSE)

loo_file <- file.path(loo_dir, paste0(model_name, ".rdata"))

fit <- readRDS(
  file.path(fit_dir, paste0(model_name, ".rds"))
)