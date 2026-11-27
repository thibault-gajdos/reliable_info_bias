

# ============================================================
# EXPERIMENT 12 — EXPLICIT UNDIRECTED
# Two-channel learning model with instruction-based prior
#
# Designed for Apocrita (QMUL HPC)
#
# Model: learning_2channel_instr
# Instruction: 3 = One colour is more probable
#
# Outputs:
#   1. Fitted CmdStan model (.rdata and .rds)
#   2. CmdStan sampling CSV files
#   3. Parameter summaries and diagnostics
#   4. LOO result (.rdata)
# ============================================================


# ============================================================
# 1. LOAD PACKAGES
# ============================================================

library(tidyverse)
library(posterior)
library(bayesplot)
library(cmdstanr)
library(loo)


# ============================================================
# 2. CONFIGURATION
# ============================================================

group_name <- "exp12_undirected"
model_name <- "learning_2channel_instr"

# Run from the Apocrita_exp12 folder.
# The Slurm submission script will set this directory.

data_file <- "data_priorbelief_aware_exp12.rdata"

stan_file <- paste0(model_name, ".stan")

# Check that both required files exist
if (!file.exists(data_file)) {
  stop("Missing data file: ", data_file)
}

if (!file.exists(stan_file)) {
  stop("Missing Stan model: ", stan_file)
}

# Output directories
fit_dir <- file.path(
  "results", "fits", group_name
)

loo_dir <- file.path(
  "results", "loo", group_name
)

csv_dir <- file.path(fit_dir, "csv")

dir.create(
  fit_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  loo_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  csv_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

fit_file <- file.path(
  fit_dir,
  paste0(model_name, ".rdata")
)

fit_rds_file <- file.path(
  fit_dir,
  paste0(model_name, ".rds")
)

loo_file <- file.path(
  loo_dir,
  paste0(model_name, ".rdata")
)

cat("\n========================================\n")
cat("EXPERIMENT 12 — EXPLICIT UNDIRECTED\n")
cat("========================================\n")

cat("Group:", group_name, "\n")
cat("Model:", model_name, "\n")
cat("Working directory:", getwd(), "\n")


# ============================================================
# 3. LOAD EXPERIMENT DATA
# ============================================================

load(data_file)

if (!exists("data") || !is.data.frame(data)) {
  stop("Expected a data frame named 'data' in the .rdata file.")
}

data <- data %>%
  arrange(ParticipantPrivateID, TrialNumber)

cat("\nData loaded successfully.\n")
cat("Total rows:", nrow(data), "\n")


# ============================================================
# 4. CHECK REQUIRED VARIABLES
# ============================================================

required_columns <- c(
  "ParticipantPrivateID",
  "TrialNumber",
  "Manipulation_ResponseButtonOrder",
  "Response",
  "CorrectResponse"
)

color_columns <- paste0("color_", 1:6)
proba_columns <- paste0("proba_", 1:6)

required_columns <- c(
  required_columns,
  color_columns,
  proba_columns
)

missing_columns <- setdiff(
  required_columns,
  names(data)
)

if (length(missing_columns) > 0) {
  stop(
    "Missing columns: ",
    paste(missing_columns, collapse = ", ")
  )
}


# ============================================================
# 5. RECODE PARTICIPANT CHOICES
# ============================================================

# Original Experiment 12 coding:
#
# Manipulation_ResponseButtonOrder = 1:
#   Response 1 = Blue
#   Response 0 = Red
#
# Manipulation_ResponseButtonOrder = 0:
#   Response 0 = Blue
#   Response 1 = Red
#
# Stan requires:
#   Blue = 1
#   Red  = 2

data <- data %>%
  mutate(
    choice = case_when(
      Manipulation_ResponseButtonOrder == 1 &
        Response == 0 ~ 2L,
      
      Manipulation_ResponseButtonOrder == 1 &
        Response == 1 ~ 1L,
      
      Manipulation_ResponseButtonOrder == 0 &
        Response == 0 ~ 1L,
      
      Manipulation_ResponseButtonOrder == 0 &
        Response == 1 ~ 2L,
      
      TRUE ~ NA_integer_
    )
  )


# ============================================================
# 6. RECODE SAMPLE COLOURS
# ============================================================

# Blue = 1
# Red  = 2

data <- data %>%
  mutate(
    across(
      all_of(color_columns),
      ~ case_when(
        tolower(as.character(.)) == "blue" ~ 1L,
        tolower(as.character(.)) == "red"  ~ 2L,
        TRUE ~ NA_integer_
      )
    )
  )


# ============================================================
# 7. COUNT SAMPLES PER DECISION
# ============================================================

data <- data %>%
  rowwise() %>%
  mutate(
    sample_number = sum(
      !is.na(c_across(all_of(proba_columns)))
    )
  ) %>%
  ungroup()


# ============================================================
# 8. RECODE FEEDBACK
# ============================================================

# Preserve original Experiment 12 feedback coding.
#
# Blue correct = 1
# Red correct  = 0
#
# This assumes CorrectResponse is encoded in the
# displayed button order, as in the original script.
#
# This mapping must be validated against the
# experiment's actual correct-colour variable.

data <- data %>%
  mutate(
    feedback = case_when(
      Manipulation_ResponseButtonOrder == 1 &
        CorrectResponse == 1 ~ 1L,
      
      Manipulation_ResponseButtonOrder == 1 &
        CorrectResponse == 0 ~ 0L,
      
      Manipulation_ResponseButtonOrder == 0 &
        CorrectResponse == 0 ~ 1L,
      
      Manipulation_ResponseButtonOrder == 0 &
        CorrectResponse == 1 ~ 0L,
      
      TRUE ~ NA_integer_
    )
  )


# ============================================================
# 9. CHECK RECODING
# ============================================================

stopifnot(
  !anyNA(data$choice),
  !anyNA(data$feedback),
  all(data$choice %in% c(1L, 2L)),
  all(data$feedback %in% c(0L, 1L)),
  all(data$sample_number >= 1L),
  all(data$sample_number <= 6L)
)

if (anyDuplicated(
  data[c("ParticipantPrivateID", "TrialNumber")]
)) {
  stop("Duplicate participant/trial combinations detected.")
}

cat("\nChoice coding:\n")
print(table(data$choice))

cat("\nFeedback coding:\n")
print(table(data$feedback))

cat("\nSamples per decision:\n")
print(table(data$sample_number))


# ============================================================
# 10. PARTICIPANT STRUCTURE
# ============================================================

d <- data %>%
  group_by(ParticipantPrivateID) %>%
  summarise(
    t_subjs = n(),
    .groups = "drop"
  )

t_subjs <- as.integer(d$t_subjs)
subjs <- d$ParticipantPrivateID

N <- nrow(d)
T_max <- max(t_subjs)
I_max <- max(data$sample_number)

cat("\n========================================\n")
cat("DATA STRUCTURE\n")
cat("========================================\n")

cat("Number of participants:", N, "\n")
cat("Maximum decisions:", T_max, "\n")
cat("Maximum samples:", I_max, "\n")
cat("Total decisions:", sum(t_subjs), "\n")


# ============================================================
# 11. INSTRUCTION CONDITION
# ============================================================

# Stan instruction codes:
#
# 1 = Blue more likely
# 2 = Red more likely
# 3 = One colour more likely (undirected)
# 4 = No instruction
#
# All Exp12 participants receive condition 3.

instr <- rep(3L, N)

stopifnot(
  length(instr) == N,
  all(instr == 3L)
)

cat("\nInstruction condition: 3 (Undirected)\n")


# ============================================================
# 12. INITIALISE STAN ARRAYS
# ============================================================

choice <- array(
  -1L,
  dim = c(N, T_max)
)

color <- array(
  -1L,
  dim = c(N, T_max, I_max)
)

proba <- array(
  -1.0,
  dim = c(N, T_max, I_max)
)

sample <- array(
  -1L,
  dim = c(N, T_max)
)

feedback <- array(
  0L,
  dim = c(N, T_max)
)


# ============================================================
# 13. FILL ARRAYS
# ============================================================

for (n in seq_len(N)) {
  
  t <- t_subjs[n]
  
  data_subj <- data %>%
    filter(
      ParticipantPrivateID == subjs[n]
    ) %>%
    arrange(TrialNumber)
  
  choice[n, seq_len(t)] <- data_subj$choice
  
  feedback[n, seq_len(t)] <- data_subj$feedback
  
  for (k in seq_len(t)) {
    
    data_subj_t <- data_subj[k, ]
    
    n_samples <- data_subj_t$sample_number
    
    sample[n, k] <- n_samples
    
    for (i in seq_len(n_samples)) {
      
      color_var <- paste0("color_", i)
      proba_var <- paste0("proba_", i)
      
      color[n, k, i] <- data_subj[[color_var]][k]
      
      # Original experiment stores percentages 50, 55, 65.
      # Stan requires probabilities 0.50, 0.55, 0.65.
      
      proba[n, k, i] <- (
        data_subj[[proba_var]][k] / 100
      )
    }
  }
}


# ============================================================
# 14. VALIDATE STAN ARRAYS
# ============================================================

for (n in seq_len(N)) {
  
  for (t in seq_len(t_subjs[n])) {
    
    indices <- seq_len(sample[n, t])
    
    stopifnot(
      choice[n, t] %in% c(1L, 2L),
      feedback[n, t] %in% c(0L, 1L),
      all(color[n, t, indices] %in% c(1L, 2L)),
      all(proba[n, t, indices] > 0),
      all(proba[n, t, indices] < 1)
    )
  }
}

cat("\nAll Stan data checks passed.\n")


# ============================================================
# 15. CREATE STAN DATA LIST
# ============================================================

data_list <- list(
  N = N,
  T_max = T_max,
  I_max = I_max,
  Tsubj = t_subjs,
  color = color,
  proba = proba,
  choice = choice,
  sample = sample,
  feedback = feedback,
  instr = instr,
  grainsize = 5L
)

# Save processed Stan data for reproducibility
saveRDS(
  data_list,
  file = file.path(
    fit_dir, "stan_data_exp12.rds"
  )
)


# ============================================================
# 16. COMPILE STAN MODEL
# ============================================================

cat("\n========================================\n")
cat("COMPILING STAN MODEL\n")
cat("========================================\n")

model <- cmdstan_model(
  stan_file = stan_file,
  force_recompile = TRUE,
  cpp_options = list(
    stan_threads = TRUE
  ),
  stanc_options = list("O1"),
  compile_model_methods = TRUE
)

cat("\nStan model ready.\n")


# ============================================================
# 17. RUN MCMC SAMPLING
# ============================================================

cat("\n========================================\n")
cat("STARTING MCMC SAMPLING\n")
cat("========================================\n")

start_time <- Sys.time()

fit <- model$sample(
  data = data_list,
  seed = 4321,
  
  chains = 4,
  parallel_chains = 4,
  threads_per_chain = 5,
  
  iter_warmup = 2000,
  iter_sampling = 1000,
  
  max_treedepth = 12,
  adapt_delta = 0.9,
  
  save_warmup = FALSE,
  
  output_dir = csv_dir,
  refresh = 100
)

sampling_end <- Sys.time()

cat("\nSampling finished.\n")

cat(
  "Sampling duration:",
  as.numeric(
    difftime(
      sampling_end,
      start_time,
      units = "mins"
    )
  ),
  "minutes\n"
)

# Stop here if any CmdStan chain failed.
# Do not save a partially failed fit as a completed fit.
fit$return_codes()
if (any(fit$return_codes() != 0L)) {
  stop("One or more CmdStan chains failed.")
}


# ============================================================
# 18. SAVE FIT IMMEDIATELY
# ============================================================

cat("\n========================================\n")
cat("SAVING FIT\n")
cat("========================================\n")

# Read the generated posterior draws.
invisible(fit$draws())

# Portable CmdStanR fit object
fit$save_object(
  file = fit_rds_file
)

# Original .rdata format
save(
  fit,
  subjs,
  data_list,
  file = fit_file
)

cat("\nFit saved to:\n")
cat(fit_file, "\n")

cat("\nRDS fit saved to:\n")
cat(fit_rds_file, "\n")

cat("\nCmdStan CSV files in:\n")
cat(csv_dir, "\n")


# ============================================================
# 19. PARAMETER SUMMARY
# ============================================================

cat("\n========================================\n")
cat("POSTERIOR PARAMETER SUMMARY\n")
cat("========================================\n")

parameter_names <- c(
  "mu_alpha",
  "mu_beta",
  "mu_lambda",
  "mu_alpha0",
  "mu_beta0",
  "mu_delta",
  "mu_rho",
  "Delta"
)

parameter_summary <- fit$summary(
  variables = parameter_names
)

print(parameter_summary)

write.csv(
  parameter_summary,
  file = file.path(
    fit_dir, "parameter_summary.csv"
  ),
  row.names = FALSE
)


# ============================================================
# 20. MCMC DIAGNOSTICS
# ============================================================

cat("\n========================================\n")
cat("MCMC DIAGNOSTICS\n")
cat("========================================\n")

diagnostics <- fit$diagnostic_summary()

print(diagnostics)

saveRDS(
  diagnostics,
  file = file.path(
    fit_dir, "diagnostics.rds"
  )
)

# Save complete parameter summary
full_summary <- fit$summary()

write.csv(
  full_summary,
  file = file.path(
    fit_dir, "full_parameter_summary.csv"
  ),
  row.names = FALSE
)


# ============================================================
# 21. COMPUTE LOO
# ============================================================

cat("\n========================================\n")
cat("STARTING LOO\n")
cat("========================================\n")

loo_start <- Sys.time()

# Preserve the original moment-matching setting.
# A LOO error will not remove the already-saved fit.

loo_result <- tryCatch(
  {
    fit$loo(
      cores = 10,
      moment_match = TRUE
    )
  },
  error = function(e) {
    message(
      "\nLOO failed: ",
      conditionMessage(e)
    )
    NULL
  }
)


# ============================================================
# 22. SAVE LOO
# ============================================================

if (!is.null(loo_result)) {
  
  print(loo_result)
  
  save(
    loo_result,
    file = loo_file
  )
  
  cat("\nLOO successfully saved to:\n")
  cat(loo_file, "\n")
  
} else {
  
  cat("\nLOO did not complete.\n")
  cat("The fitted model has already been saved.\n")
}

loo_end <- Sys.time()

cat(
  "\nLOO duration:",
  as.numeric(
    difftime(
      loo_end,
      loo_start,
      units = "mins"
    )
  ),
  "minutes\n"
)


# ============================================================
# 23. FINAL REPORT
# ============================================================

end_time <- Sys.time()

total_minutes <- as.numeric(
  difftime(
    end_time,
    start_time,
    units = "mins"
  )
)

cat("\n========================================\n")
cat("EXPERIMENT 12 RUN FINISHED\n")
cat("========================================\n")

cat("\nGroup:", group_name, "\n")
cat("Model:", model_name, "\n")
cat("Participants:", N, "\n")
cat("Decisions:", sum(t_subjs), "\n")

cat("\nTotal elapsed time:",
    round(total_minutes, 2),
    "minutes\n")

cat("\nFit file:\n", fit_file, "\n")
cat("\nRDS file:\n", fit_rds_file, "\n")

if (!is.null(loo_result)) {
  cat("\nLOO file:\n", loo_file, "\n")
}

cat("\nCompleted.\n")
