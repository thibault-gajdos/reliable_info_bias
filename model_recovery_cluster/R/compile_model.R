## Compile the Stan model once, before submitting the jobs (avoids parallel
## compilations). Run from model_recovery_cluster/:
##   Rscript R/compile_model.R
suppressMessages(library(cmdstanr))
m <- cmdstan_model("stan/base_rate_learning.stan",
                   cpp_options = list(stan_threads = TRUE),
                   stanc_options = list("O1"))
cat("Compiled:", m$exe_file(), "\n")
