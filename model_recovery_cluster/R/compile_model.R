## Compile the Stan models once, before submitting the jobs (avoids parallel
## compilations). Run from model_recovery_cluster/:
##   Rscript R/compile_model.R
suppressMessages(library(cmdstanr))
for (f in c("stan/base_rate_learning.stan", "stan/base_rate_learning_groups.stan")) {
  m <- cmdstan_model(f, cpp_options = list(stan_threads = TRUE), stanc_options = list("O1"))
  cat("Compiled:", m$exe_file(), "\n")
}
