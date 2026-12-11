## Build the experimental designs used to simulate the recovery data sets.
## Run once, from model_recovery_cluster/, inside the reliable_info_bias repo
## (the raw data are read from ../data/):
##   Rscript R/prepare_designs.R
## Outputs: data/design_exp12.rds (study A) and data/design_exp13.rds (study B).
## A design holds everything the Stan model needs except the choices: the
## samples (colour, stated reliability) and the feedback of each trial, the
## instructed colour and the group of each subject. The feedback does not
## depend on the choices, so the real sequences can be reused as they are.
## The data handling is the same as in R/fit_model.R.

suppressMessages(library(dplyr))

data_dir <- "../data"
stopifnot(dir.exists(data_dir))

load_data <- function(f) { e <- new.env(); load(f, envir = e); e$data }

make_design <- function(files, experiment) {
  data <- bind_rows(lapply(seq_len(nrow(files)), function(j) {
    d <- load_data(file.path(data_dir, files$file[j]))
    if (!"ResponseButtonOrder" %in% names(d)) {
      d <- d %>% rename(ResponseButtonOrder = Manipulation_ResponseButtonOrder)
    }
    if (!"InstructedPrior" %in% names(d)) d$InstructedPrior <- NA_integer_
    d %>% select(ParticipantPrivateID, ResponseButtonOrder, CorrectResponse,
                 TrialNumber, Prior_Belief, InstructedPrior,
                 starts_with("proba_"), starts_with("color_")) %>%
      mutate(group = files$group[j], label = files$label[j])
  }))
  ## Feedback: 1 = Blue correct, 0 = Red correct
  data <- data %>%
    mutate(feedback = case_when(
             ResponseButtonOrder == 1 & CorrectResponse == 1 ~ 1L,
             ResponseButtonOrder == 1 & CorrectResponse == 0 ~ 0L,
             ResponseButtonOrder == 0 & CorrectResponse == 0 ~ 1L,
             ResponseButtonOrder == 0 & CorrectResponse == 1 ~ 0L),
           across(starts_with("color_"), ~ case_when(. == "blue" ~ 1L, . == "red" ~ 2L)))
  data$sample_number <- rowSums(!is.na(select(data, starts_with("proba_"))))

  subj <- data %>% group_by(ParticipantPrivateID) %>%
    summarise(group = first(group), label = first(label), T = n(),
              majority = first(Prior_Belief), instructed = first(InstructedPrior),
              .groups = "drop") %>%
    mutate(ref = if (experiment == "exp13") instructed else majority,
           instr_c = if (experiment == "exp13") ifelse(instructed == 1, 1L, -1L) else 0L,
           grp = match(group, unique(files$group)))
  ids <- subj$ParticipantPrivateID
  N <- length(ids); T_max <- max(subj$T); I_max <- max(data$sample_number)

  feedback <- array(0L, c(N, T_max))
  sample   <- array(-1L, c(N, T_max))
  color    <- array(-1L, c(N, T_max, I_max))
  proba    <- array(-1, c(N, T_max, I_max))
  for (n in 1:N) {
    d <- data %>% filter(ParticipantPrivateID == ids[n]) %>% arrange(TrialNumber)
    t <- nrow(d)
    feedback[n, 1:t] <- d$feedback
    sample[n, 1:t] <- d$sample_number
    for (k in 1:t) for (i in 1:d$sample_number[k]) {
      color[n, k, i] <- d[[paste0("color_", i)]][k]
      proba[n, k, i] <- d[[paste0("proba_", i)]][k] / 100
    }
  }
  stopifnot(!anyNA(data$feedback), all(color[color != -1] %in% 1:2),
            all(proba[proba != -1] > 0 & proba[proba != -1] < 1))
  list(experiment = experiment, N = N, T_max = T_max, I_max = I_max, Tsubj = subj$T,
       sample = sample, color = color, proba = proba, feedback = feedback,
       instr_c = subj$instr_c, ref = subj$ref, G = length(unique(files$group)),
       grp = subj$grp, label = subj$label, id = ids)
}

dir.create("data", showWarnings = FALSE)
d12 <- make_design(data.frame(file = "data_priorbelief_aware_exp12.rdata",
                              group = "Exp12", label = "Undirected"), "exp12")
d13 <- make_design(data.frame(file = c("data_priorbelief_truthful_exp13.rdata",
                                       "data_priorbelief_deceptive_exp13.rdata"),
                              group = c("True", "Deceptive"), label = c("True", "Deceptive")), "exp13")
saveRDS(d12, "data/design_exp12.rds")
saveRDS(d13, "data/design_exp13.rds")
cat("exp12:", d12$N, "subjects,", d12$T_max, "trials\n")
cat("exp13:", d13$N, "subjects,", d13$T_max, "trials;", table(d13$label), "\n")
