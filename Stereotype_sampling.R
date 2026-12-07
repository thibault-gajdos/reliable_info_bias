
# ============================================================
# RANDOM SAMPLING: 240 UNIQUE OCCUPATION PAIRS
# ============================================================
# Run in RStudio using Source.
# Select the ORIGINAL database CSV when prompted.
#
# Each selected item has:
#   - One unique occupation pair
#   - One adjective
#   - Prior probability of occupation A between 25% and 75%
#
# No matching of adjectives or four-profile structure.
# ============================================================

args <- commandArgs(trailingOnly = TRUE)

input <- if (length(args)) args[1] else file.choose()

out <- if (length(args) >= 2) {
  args[2]
} else {
  file.path(dirname(input), "sampling_240_unique_pairs")
}

set.seed(20261102)

# ------------------------------------------------------------
# 1. LOAD DATABASE
# ------------------------------------------------------------

d <- read.csv(input, stringsAsFactors = FALSE)

needed <- c(
  "group1", "group2", "adjective",
  "score1_gpt4", "score2_gpt4"
)

stopifnot(all(needed %in% names(d)))

d$database_row <- seq_len(nrow(d))

for (k in needed[1:3]) {
  d[[k]] <- trimws(d[[k]])
}

# ------------------------------------------------------------
# 2. CLEAN DATABASE
# ------------------------------------------------------------

exclude <- c(
  "sixteen year old",
  "hippy",
  "environmental activist"
)

d <- subset(
  d,
  complete.cases(d[needed]) &
    nzchar(group1) &
    nzchar(group2) &
    nzchar(adjective) &
    group1 != group2 &
    !tolower(group1) %in% exclude &
    !tolower(group2) %in% exclude &
    score1_gpt4 > 0 &
    score1_gpt4 <= 100 &
    score2_gpt4 > 0 &
    score2_gpt4 <= 100
)

# ------------------------------------------------------------
# 3. STANDARDISE OCCUPATION PAIRS
# ------------------------------------------------------------

# Alphabetical ordering ensures that A/B and B/A
# are recognised as the same occupation pair.

jobs <- sort(
  unique(c(d$group1, d$group2)),
  method = "radix"
)

first <- match(d$group1, jobs) < match(d$group2, jobs)

d$occupation_A <- ifelse(first, d$group1, d$group2)
d$occupation_B <- ifelse(first, d$group2, d$group1)

d$occupation_pair <- paste(
  d$occupation_A,
  d$occupation_B,
  sep = " / "
)

d$score_A <- ifelse(
  first, d$score1_gpt4, d$score2_gpt4
)

d$score_B <- ifelse(
  first, d$score2_gpt4, d$score1_gpt4
)

stopifnot(
  !anyDuplicated(
    d[c("occupation_A", "occupation_B", "adjective")]
  )
)

# ------------------------------------------------------------
# 4. CALCULATE STEREOTYPE PROBABILITIES
# ------------------------------------------------------------

d$probability_A <- with(
  d, score_A / (score_A + score_B)
)

d$probability_B <- 1 - d$probability_A

d$probability_favoured <- pmax(
  d$probability_A,
  d$probability_B
)

d$log_odds_A <- with(
  d, log(score_A / score_B)
)

d$stereotype_strength <- abs(d$log_odds_A)

d$typicality_difference <- abs(
  d$score_A - d$score_B
)

d$population_base_rate_A <- 0.5
d$population_base_rate_B <- 0.5

# ------------------------------------------------------------
# 5. FILTER TO PRIOR PROBABILITIES 25%-75%
# ------------------------------------------------------------

d <- d[
  d$probability_A >= 0.25 &
    d$probability_A <= 0.75,
]

breaks <- seq(25, 75, 5)

labels <- c(
  paste0(head(breaks, -2), "-<", breaks[2:10], "%"),
  "70-75%"
)

bin <- function(p) {
  cut(
    round(100 * p, 10),
    breaks = breaks,
    labels = labels,
    right = FALSE,
    include.lowest = TRUE
  )
}

# Include exactly 75% in the final interval.
bin <- function(p) {
  x <- round(100 * p, 10)
  x[x == 75] <- 75 - 1e-9
  
  cut(
    x,
    breaks = breaks,
    labels = labels,
    right = FALSE,
    include.lowest = TRUE
  )
}

d$probability_range <- bin(d$probability_A)

# ------------------------------------------------------------
# 6. RANDOMLY SAMPLE 240 UNIQUE OCCUPATION PAIRS
# ------------------------------------------------------------

# Group all eligible items by occupation pair.
pair_groups <- split(
  seq_len(nrow(d)),
  d$occupation_pair
)

n_pairs <- length(pair_groups)

cat("Eligible items:", nrow(d), "\n")
cat("Eligible unique occupation pairs:", n_pairs, "\n")

if (n_pairs < 240) {
  stop(
    paste(
      "Only", n_pairs,
      "unique occupation pairs are available.",
      "Cannot sample 240 unique pairs."
    )
  )
}

# Randomly choose 240 occupation pairs.
selected_pairs <- sample(
  names(pair_groups),
  size = 240,
  replace = FALSE
)

# For each pair, randomly select one adjective/item.
chosen <- vapply(
  selected_pairs,
  function(pair) {
    sample(pair_groups[[pair]], size = 1)
  },
  integer(1)
)

s <- d[chosen, , drop = FALSE]

# Randomise trial order.
s <- s[sample.int(nrow(s)), , drop = FALSE]

rownames(s) <- NULL

# ------------------------------------------------------------
# 7. ADD IDENTIFIERS AND TYPICALITY REGIONS
# ------------------------------------------------------------

s$item_id <- sprintf(
  "S%03d",
  seq_len(nrow(s))
)

s$typicality_region <- paste(
  ifelse(s$score_A >= 50, "A high", "A low"),
  ifelse(s$score_B >= 50, "B high", "B low"),
  sep = " / "
)

s$grid_A <- pmin(
  10L, floor(s$score_A / 10) + 1L
)

s$grid_B <- pmin(
  10L, floor(s$score_B / 10) + 1L
)

s$grid_cell <- s$grid_A + 10L * (s$grid_B - 1L)

# ------------------------------------------------------------
# 8. SELECT OUTPUT COLUMNS
# ------------------------------------------------------------

s <- s[c(
  "item_id",
  "database_row",
  "occupation_pair",
  "occupation_A",
  "occupation_B",
  "adjective",
  "score_A",
  "score_B",
  "typicality_difference",
  "log_odds_A",
  "stereotype_strength",
  "population_base_rate_A",
  "population_base_rate_B",
  "probability_A",
  "probability_B",
  "probability_favoured",
  "probability_range",
  "typicality_region",
  "grid_A",
  "grid_B",
  "grid_cell"
)]

# ------------------------------------------------------------
# 9. CHECK SAMPLE
# ------------------------------------------------------------

stopifnot(
  nrow(s) == 240,
  length(unique(s$occupation_pair)) == 240,
  all(s$probability_A >= 0.25),
  all(s$probability_A <= 0.75),
  !anyNA(s$probability_range)
)

cat("\nSAMPLING RESULTS\n")
cat("-----------------------------\n")
cat("Selected items:", nrow(s), "\n")
cat(
  "Unique occupation pairs:",
  length(unique(s$occupation_pair)), "\n"
)
cat(
  "Unique occupations:",
  length(unique(c(s$occupation_A, s$occupation_B))), "\n"
)
cat(
  "Unique adjectives:",
  length(unique(s$adjective)), "\n"
)

cat("\nPrior probability distribution:\n")
print(table(s$probability_range))

cat("\nTypicality regions:\n")
print(table(s$typicality_region))

# ------------------------------------------------------------
# 10. OCCUPATION-LEVEL DETAILS
# ------------------------------------------------------------

details <- function(job, other, prob) {
  data.frame(
    item_id = s$item_id,
    occupation = job,
    other_occupation = other,
    adjective = s$adjective,
    probability = prob,
    probability_range = bin(prob)
  )
}

occ <- rbind(
  details(
    s$occupation_A,
    s$occupation_B,
    s$probability_A
  ),
  details(
    s$occupation_B,
    s$occupation_A,
    s$probability_B
  )
)

occupation_counts <- sort(
  table(occ$occupation),
  decreasing = TRUE
)

adjective_counts <- sort(
  table(s$adjective),
  decreasing = TRUE
)

cat("\nMost repeated occupations:\n")
print(head(occupation_counts, 15))

cat("\nMost repeated adjectives:\n")
print(head(adjective_counts, 15))

# ------------------------------------------------------------
# 11. SAVE CSV FILES
# ------------------------------------------------------------

dir.create(
  out,
  recursive = TRUE,
  showWarnings = FALSE
)

write.csv(
  s,
  file.path(out, "experiment_items_240.csv"),
  row.names = FALSE,
  na = ""
)

write.csv(
  occ,
  file.path(out, "occupation_item_details.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 12. PLOT PROBABILITY DISTRIBUTIONS
# ------------------------------------------------------------

distributions <- function() {
  par(mfrow = c(1, 2), mar = c(6, 4, 3, 1))
  
  hist(
    d$probability_A,
    breaks = seq(0, 1, 0.05),
    col = "steelblue",
    border = "white",
    main = "Eligible inventory",
    xlab = "Derived probability of A",
    xlim = c(0, 1)
  )
  
  abline(v = c(0.25, 0.75), lty = 2)
  
  barplot(
    table(s$probability_range),
    las = 2,
    col = "darkcyan",
    main = "Randomly selected 240 items",
    ylab = "Number of items"
  )
}

png(
  file.path(out, "probability_distributions.png"),
  width = 1800,
  height = 800,
  res = 150
)

distributions()
invisible(dev.off())

# ------------------------------------------------------------
# 13. GENERATE SAMPLING CHECKS PDF
# ------------------------------------------------------------

pdf(
  file.path(out, "sampling_checks.pdf"),
  width = 10,
  height = 7,
  useDingbats = FALSE
)

distributions()

# Plot selected items over the entire eligible inventory.

scatter <- function(bg, sel, title) {
  plot(
    bg$score_A,
    bg$score_B,
    pch = 16,
    cex = 0.24,
    col = adjustcolor("grey45", 0.12),
    xlim = c(0, 100),
    ylim = c(0, 100),
    asp = 1,
    xlab = "Typicality of Job A",
    ylab = "Typicality of Job B",
    main = title
  )
  
  abline(0, 1, lty = 2, col = "grey60")
  
  points(
    sel$score_A,
    sel$score_B,
    pch = 16,
    cex = 0.8,
    col = "darkcyan"
  )
}

par(mfrow = c(1, 1))

scatter(
  d,
  s,
  "Random sample over eligible inventory"
)

# Separate plots for each probability range.

par(mfrow = c(2, 2))

for (lab in labels) {
  scatter(
    subset(d, probability_range == lab),
    subset(s, probability_range == lab),
    lab
  )
}

# Typicality-region distribution.

par(mfrow = c(1, 1), mar = c(8, 4, 3, 1))

barplot(
  table(s$typicality_region),
  las = 2,
  col = "darkcyan",
  main = "Selected typicality combinations",
  ylab = "Number of items"
)

# Occupation repetitions.

par(mar = c(4, 12, 3, 1))

top_occ <- head(occupation_counts, 20)

barplot(
  rev(top_occ),
  horiz = TRUE,
  las = 1,
  col = "steelblue",
  xlab = "Appearances",
  main = "Most repeated occupations"
)

# Adjective repetitions.

top_adj <- head(adjective_counts, 20)

barplot(
  rev(top_adj),
  horiz = TRUE,
  las = 1,
  col = "steelblue",
  xlab = "Appearances",
  main = "Most repeated adjectives"
)

invisible(dev.off())

# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

cat("\nSAMPLING COMPLETE\n")
cat("-----------------------------\n")
cat("240 items randomly selected.\n")
cat("240 unique occupation pairs.\n")
cat("One adjective per pair.\n")
cat("Prior probability restricted to 25%-75%.\n")
cat("No forced typicality profiles.\n")
cat("No forced probability-bin balancing.\n")

cat(
  "\nOutputs saved to:\n",
  normalizePath(out),
  "\n"
)


















# ==========================================================
# SPATIALLY BALANCED SAMPLING: 240 UNIQUE OCCUPATION PAIRS
# ==========================================================

# Run using Source in RStudio.
# Select the ORIGINAL database CSV when prompted.

args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args)) args[1] else file.choose()

out <- if (length(args) >= 2) args[2] else {
  file.path(dirname(input), "sampling_240_spatially_balanced")
}

set.seed(20261102)

# 1. LOAD AND CLEAN THE DATABASE

d <- read.csv(input, stringsAsFactors = FALSE)

needed <- c(
  "group1", "group2", "adjective",
  "score1_gpt4", "score2_gpt4"
)

if (!all(needed %in% names(d))) {
  stop("Missing required database columns.")
}

d$database_row <- seq_len(nrow(d))

for (k in needed[1:3]) {
  d[[k]] <- trimws(d[[k]])
}

exclude <- c(
  "sixteen year old", "hippy",
  "environmental activist"
)

d <- subset(
  d,
  complete.cases(d[needed]) &
    nzchar(group1) &
    nzchar(group2) &
    nzchar(adjective) &
    group1 != group2 &
    !tolower(group1) %in% exclude &
    !tolower(group2) %in% exclude &
    score1_gpt4 > 0 &
    score1_gpt4 <= 100 &
    score2_gpt4 > 0 &
    score2_gpt4 <= 100
)

# 2. STANDARDISE OCCUPATION PAIRS

jobs <- sort(
  unique(c(d$group1, d$group2)),
  method = "radix"
)

first <- match(d$group1, jobs) < match(d$group2, jobs)

d$occupation_A <- ifelse(first, d$group1, d$group2)
d$occupation_B <- ifelse(first, d$group2, d$group1)

d$occupation_pair <- paste(
  d$occupation_A, d$occupation_B, sep = " / "
)

d$score_A <- ifelse(
  first, d$score1_gpt4, d$score2_gpt4
)

d$score_B <- ifelse(
  first, d$score2_gpt4, d$score1_gpt4
)

if (anyDuplicated(
  d[c("occupation_A", "occupation_B", "adjective")]
)) {
  stop("Duplicate pair/adjective combinations.")
}

# 3. CALCULATE PRIOR PROBABILITIES

d$probability_A <- with(
  d, score_A / (score_A + score_B)
)

d$probability_B <- 1 - d$probability_A

d$probability_favoured <- pmax(
  d$probability_A, d$probability_B
)

d$log_odds_A <- with(d, log(score_A / score_B))
d$stereotype_strength <- abs(d$log_odds_A)

d$typicality_difference <- abs(
  d$score_A - d$score_B
)

d$population_base_rate_A <- 0.5
d$population_base_rate_B <- 0.5

# Keep probabilities between 25% and 75%.

d <- d[
  d$probability_A >= 0.25 &
    d$probability_A <= 0.75,
  , drop = FALSE
]

breaks <- seq(25, 75, 5)

labels <- c(
  paste0(head(breaks, -2), "-<", breaks[2:10], "%"),
  "70-75%"
)

bin <- function(p) {
  cut(
    pmin(round(100 * p, 10), 75 - 1e-9),
    breaks = breaks,
    labels = labels,
    right = FALSE,
    include.lowest = TRUE
  )
}

d$probability_range <- bin(d$probability_A)

# 4. DIVIDE THE TYPICALITY SPACE INTO A 5 x 5 GRID

# Each cell covers a 20-point interval on both axes.

d$spatial_A <- pmin(
  5L, floor(d$score_A / 20) + 1L
)

d$spatial_B <- pmin(
  5L, floor(d$score_B / 20) + 1L
)

d$spatial_cell <- paste(
  d$spatial_A, d$spatial_B, sep = ":"
)

# 5. GROUP ITEMS BY PAIR AND SPATIAL CELL

by_pair <- split(
  seq_len(nrow(d)),
  d$occupation_pair
)

if (length(by_pair) < 240) {
  stop("Fewer than 240 eligible occupation pairs.")
}

by_cell <- split(
  seq_len(nrow(d)),
  d$spatial_cell
)

# 6. SPATIALLY BALANCED RANDOM SELECTION

draw_spatial <- function() {
  
  used_pairs <- character(0)
  chosen <- integer(0)
  
  cell_counts <- setNames(
    integer(length(by_cell)),
    names(by_cell)
  )
  
  for (step in seq_len(240)) {
    
    # Remove candidates belonging to pairs
    # that have already been selected.
    
    candidates <- lapply(by_cell, function(rows) {
      rows[!(
        d$occupation_pair[rows] %in% used_pairs
      )]
    })
    
    available_cells <- names(candidates)[
      lengths(candidates) > 0
    ]
    
    if (!length(available_cells)) {
      return(NULL)
    }
    
    # Find the least-represented available cells.
    
    min_count <- min(cell_counts[available_cells])
    
    tied <- available_cells[
      cell_counts[available_cells] == min_count
    ]
    
    # Randomly choose among equally represented cells.
    
    cell <- sample(tied, 1)
    
    # Randomly select an unused occupation pair
    # within the chosen cell.
    
    possible_pairs <- unique(
      d$occupation_pair[candidates[[cell]]]
    )
    
    pair <- sample(possible_pairs, 1)
    
    # Randomly choose one eligible adjective for that pair.
    
    eligible_rows <- candidates[[cell]][
      d$occupation_pair[candidates[[cell]]] == pair
    ]
    
    row <- eligible_rows[
      sample.int(length(eligible_rows), 1)
    ]
    
    chosen <- c(chosen, row)
    used_pairs <- c(used_pairs, pair)
    
    cell_counts[cell] <- cell_counts[cell] + 1L
  }
  
  chosen
}

# Retry if the pair restriction makes a draw impossible.

chosen <- NULL

for (attempt in seq_len(100)) {
  chosen <- draw_spatial()
  
  if (!is.null(chosen) && length(chosen) == 240) {
    break
  }
}

if (is.null(chosen) || length(chosen) != 240) {
  stop("Could not select 240 unique pairs.")
}

# 7. RANDOMISE TRIAL ORDER

chosen <- sample(chosen)

s <- d[chosen, , drop = FALSE]
rownames(s) <- NULL

s$item_id <- sprintf("S%03d", seq_len(nrow(s)))

s$typicality_region <- paste(
  ifelse(s$score_A >= 50, "A high", "A low"),
  ifelse(s$score_B >= 50, "B high", "B low"),
  sep = " / "
)

s$grid_A <- pmin(
  10L, floor(s$score_A / 10) + 1L
)

s$grid_B <- pmin(
  10L, floor(s$score_B / 10) + 1L
)

s$grid_cell <- s$grid_A + 10L * (s$grid_B - 1L)

# 8. OUTPUT COLUMNS

s <- s[c(
  "item_id",
  "database_row",
  "occupation_pair",
  "occupation_A",
  "occupation_B",
  "adjective",
  "score_A",
  "score_B",
  "typicality_difference",
  "log_odds_A",
  "stereotype_strength",
  "population_base_rate_A",
  "population_base_rate_B",
  "probability_A",
  "probability_B",
  "probability_favoured",
  "probability_range",
  "typicality_region",
  "grid_A",
  "grid_B",
  "grid_cell"
)]

# 9. VALIDATE SAMPLE

stopifnot(
  nrow(s) == 240,
  !anyDuplicated(s$occupation_pair),
  all(s$probability_A >= 0.25),
  all(s$probability_A <= 0.75),
  !anyNA(s$probability_range)
)

# 10. CREATE OCCUPATION DETAILS

details <- function(job, other, prob) {
  data.frame(
    item_id = s$item_id,
    occupation = job,
    other_occupation = other,
    adjective = s$adjective,
    probability = prob,
    probability_range = bin(prob)
  )
}

occ <- rbind(
  details(s$occupation_A, s$occupation_B, s$probability_A),
  details(s$occupation_B, s$occupation_A, s$probability_B)
)

oc <- sort(table(occ$occupation), decreasing = TRUE)
ad <- sort(table(s$adjective), decreasing = TRUE)

# 11. SAVE CSV FILES

dir.create(
  out, recursive = TRUE, showWarnings = FALSE
)

write.csv(
  s,
  file.path(out, "experiment_items_240.csv"),
  row.names = FALSE,
  na = ""
)

write.csv(
  occ,
  file.path(out, "occupation_item_details.csv"),
  row.names = FALSE
)

# 12. PLOT PROBABILITY DISTRIBUTIONS

plot_distributions <- function() {
  
  par(mfrow = c(1, 2), mar = c(6, 4, 3, 1))
  
  hist(
    100 * d$probability_A,
    breaks = seq(25, 75, 5),
    col = "steelblue",
    border = "white",
    main = "Eligible inventory",
    xlab = "Probability of A (%)"
  )
  
  barplot(
    table(factor(s$probability_range, levels = labels)),
    las = 2,
    col = "darkcyan",
    main = "Selected items",
    ylab = "Items"
  )
}

png(
  file.path(out, "probability_distributions.png"),
  width = 1800, height = 800, res = 150
)

plot_distributions()
invisible(dev.off())

# 13. DIAGNOSTIC PLOTS

pdf(
  file.path(out, "sampling_checks.pdf"),
  width = 10, height = 7,
  useDingbats = FALSE
)

plot_distributions()

# Full inventory and selected sample.

par(mfrow = c(1, 1))

plot(
  d$score_A, d$score_B,
  pch = 16,
  cex = 0.24,
  col = adjustcolor("grey45", 0.12),
  xlim = c(0, 100),
  ylim = c(0, 100),
  asp = 1,
  xlab = "Typicality of occupation A",
  ylab = "Typicality of occupation B",
  main = "Spatially balanced sample over eligible inventory"
)

abline(0, 1, lty = 2, col = "grey60")

points(
  s$score_A, s$score_B,
  pch = 16,
  cex = 0.8,
  col = "darkcyan"
)

# Separate plot for each probability range.

par(mfrow = c(2, 2))

for (lab in labels) {
  
  a <- d[d$probability_range == lab, , drop = FALSE]
  b <- s[s$probability_range == lab, , drop = FALSE]
  
  plot(
    a$score_A, a$score_B,
    pch = 16,
    cex = 0.24,
    col = adjustcolor("grey45", 0.12),
    xlim = c(0, 100),
    ylim = c(0, 100),
    asp = 1,
    xlab = "Typicality A",
    ylab = "Typicality B",
    main = lab
  )
  
  points(
    b$score_A, b$score_B,
    pch = 16,
    cex = 0.8,
    col = "darkcyan"
  )
}

# Occupation and adjective repetition plots.

par(mfrow = c(1, 2), mar = c(5, 9, 3, 1))

barplot(
  rev(head(oc, 20)),
  horiz = TRUE,
  las = 1,
  col = "steelblue",
  main = "Top 20 occupation counts",
  xlab = "Appearances"
)

barplot(
  rev(head(ad, 20)),
  horiz = TRUE,
  las = 1,
  col = "darkcyan",
  main = "Top 20 adjective counts",
  xlab = "Appearances"
)

invisible(dev.off())

# 14. SUMMARY

cat("\nSAMPLING RESULTS\n")
cat("Eligible unique pairs:", length(by_pair), "\n")
cat("Selected items:", nrow(s), "\n")
cat("Unique selected pairs:", length(unique(s$occupation_pair)), "\n")
cat("Unique occupations:", length(oc), "\n")
cat("Unique adjectives:", length(ad), "\n")

cat("\nProbability distribution:\n")
print(table(factor(s$probability_range, levels = labels)))

cat("\nTypicality regions:\n")
print(table(s$typicality_region))

cat("\nSpatial cell distribution:\n")
print(sort(table(d$spatial_cell[chosen]), decreasing = TRUE))

cat("\nOutputs:\n", normalizePath(out), "\n")













# ============================================================
# COMPARE RANDOM AND SPATIALLY BALANCED SAMPLES
# PRIOR DISTRIBUTIONS AND EXPECTED BAYESIAN ACCURACY
# ============================================================
#
# Reads the existing 240-item samples from Queen Mary OneDrive.
# Does NOT resample or modify the original samples.
#
# Adviser reliabilities: 50%, 55%, 65%
# Six advisers per trial
# Reliabilities initially sampled independently with equal probability;
# exclude sequences in which all six reliability levels are identical.
#
# ============================================================

# 1. FILE PATHS
# ============================================================

# Standard macOS OneDrive location

root <- path.expand(
  "~/Library/CloudStorage/OneDrive-QueenMaryUniversityofLondon/New Exp"
)

# Automatically find the correct OneDrive directory
# if its name differs slightly on this Mac.

if (!dir.exists(root)) {
  
  cloud <- path.expand("~/Library/CloudStorage")
  
  drives <- list.dirs(
    cloud,
    full.names = TRUE,
    recursive = FALSE
  )
  
  drives <- drives[
    grepl("OneDrive", basename(drives), ignore.case = TRUE) &
      grepl("Queen|QMUL", basename(drives), ignore.case = TRUE)
  ]
  
  possible_roots <- file.path(drives, "New Exp")
  
  # Also allow New Exp to be inside a Drive folder.
  possible_roots <- c(
    possible_roots,
    file.path(drives, "Drive", "New Exp")
  )
  
  valid <- possible_roots[dir.exists(possible_roots)]
  
  if (!length(valid)) {
    stop(
      paste(
        "Cannot locate New Exp in Queen Mary OneDrive.",
        "Check the folder location in Finder."
      )
    )
  }
  
  root <- valid[1]
}

# Existing sampling folders

random_file <- file.path(
  root,
  "sampling_240_unique_pairs",
  "experiment_items_240.csv"
)

spatial_file <- file.path(
  root,
  "sampling_240_spatially_balanced",
  "experiment_items_240.csv"
)

# Check files exist

if (!file.exists(random_file)) {
  stop(paste("Random sample not found:", random_file))
}

if (!file.exists(spatial_file)) {
  stop(paste("Spatial sample not found:", spatial_file))
}

cat("Reading samples from:\n", root, "\n")

# Output folder

out <- file.path(
  root,
  "sampling_prior_accuracy_comparison"
)

dir.create(out, recursive = TRUE, showWarnings = FALSE)


# 2. LOAD EXISTING SAMPLES
# ============================================================

random <- read.csv(
  random_file,
  stringsAsFactors = FALSE
)

spatial <- read.csv(
  spatial_file,
  stringsAsFactors = FALSE
)

check_sample <- function(d, name) {
  
  needed <- c(
    "occupation_pair",
    "probability_A",
    "score_A",
    "score_B"
  )
  
  missing <- setdiff(needed, names(d))
  
  if (length(missing)) {
    stop(paste(
      name, "missing columns:",
      paste(missing, collapse = ", ")
    ))
  }
  
  stopifnot(
    nrow(d) == 240,
    !anyDuplicated(d$occupation_pair),
    all(is.finite(d$probability_A)),
    all(d$probability_A >= 0.25),
    all(d$probability_A <= 0.75)
  )
}

check_sample(random, "Random")
check_sample(spatial, "Spatial")

cat("\nBoth samples loaded successfully.\n")


# 3. PRIOR PROBABILITY DISTRIBUTIONS
# ============================================================

breaks <- seq(25, 75, 5)

labels <- c(
  paste0(head(breaks, -2), "-<", breaks[2:10], "%"),
  "70-75%"
)

get_bin <- function(p) {
  
  x <- round(100 * p, 10)
  
  # Include exactly 75% in the final bin.
  x[x == 75] <- 75 - 1e-9
  
  cut(
    x,
    breaks = breaks,
    labels = labels,
    right = FALSE,
    include.lowest = TRUE
  )
}

random$probability_range <- get_bin(random$probability_A)
spatial$probability_range <- get_bin(spatial$probability_A)

prior_counts <- data.frame(
  probability_range = labels,
  random = as.integer(table(random$probability_range)),
  spatial = as.integer(table(spatial$probability_range))
)

prior_counts$random_percent <- round(
  100 * prior_counts$random / 240, 2
)

prior_counts$spatial_percent <- round(
  100 * prior_counts$spatial / 240, 2
)

cat("\nPRIOR PROBABILITY DISTRIBUTIONS\n")
print(prior_counts, row.names = FALSE)


# 4. CALCULATE PRIOR-ONLY ACCURACY
# ============================================================

# Optimal choice without advisers:
# choose whichever occupation has the higher prior.

random$prior_only_accuracy <- pmax(
  random$probability_A,
  1 - random$probability_A
)

spatial$prior_only_accuracy <- pmax(
  spatial$probability_A,
  1 - spatial$probability_A
)


# 5. EXACT BAYESIAN EXPECTED ACCURACY
# ============================================================

# Assumptions:
#
# - Correct occupation A has probability p_A.
# - Each adviser guesses A or B.
# - Advisers are conditionally independent.
# - Each reliability is 50%, 55%, or 65%.
# - Initially, the three reliability levels are equally likely.
# - Exclude all-50%, all-55%, and all-65% reliability sequences.
# - The remaining 726 ordered reliability sequences are equally likely.
# - An ideal observer combines all six guesses.
#
# Calculate the expected proportion of correct choices
# across every possible adviser reliability and guess sequence.

reliability_levels <- c(0.50, 0.55, 0.65)

# All 3^6 = 729 possible reliability sequences

reliability_sequences <- as.matrix(
  expand.grid(
    rep(list(reliability_levels), 6)
  )
)

# Exclude the three sequences where all six advisers have the same reliability.
# Mixed sequences remain eligible, even if they contain only two levels.

all_same_reliability <- apply(
  reliability_sequences,
  1,
  function(r) all(r == r[1])
)

reliability_sequences <- reliability_sequences[
  !all_same_reliability,
  ,
  drop = FALSE
]

stopifnot(nrow(reliability_sequences) == 726)

# All 2^6 = 64 possible adviser guess sequences
# 1 = guesses occupation A
# 0 = guesses occupation B

guess_sequences <- as.matrix(
  expand.grid(
    rep(list(0:1), 6)
  )
)

n_rel <- nrow(reliability_sequences)
n_guess <- nrow(guess_sequences)

# Likelihood of each guess sequence if
# occupation A or B is actually correct.

lik_A <- numeric(n_rel * n_guess)
lik_B <- numeric(n_rel * n_guess)

for (i in seq_len(n_rel)) {
  
  la <- rep(1, n_guess)
  lb <- rep(1, n_guess)
  
  for (k in 1:6) {
    
    r <- reliability_sequences[i, k]
    g <- guess_sequences[, k]
    
    la <- la * ifelse(g == 1, r, 1 - r)
    lb <- lb * ifelse(g == 0, r, 1 - r)
  }
  
  index <- ((i - 1) * n_guess + 1):(i * n_guess)
  
  lik_A[index] <- la
  lik_B[index] <- lb
}

# Expected optimal accuracy for each prior.
#
# For every guess sequence, the Bayesian observer
# chooses the occupation with the larger posterior
# probability.
#
# Average over the 726 retained reliability sequences.
# n_rel below is calculated after filtering, so the denominator is 726.

expected_accuracy <- function(p) {
  
  vapply(
    p,
    function(x) {
      
      sum(
        pmax(
          x * lik_A,
          (1 - x) * lik_B
        )
      ) / n_rel
      
    },
    numeric(1)
  )
}

# Apply to the actual 240 items.

random$expected_accuracy <- expected_accuracy(
  random$probability_A
)

spatial$expected_accuracy <- expected_accuracy(
  spatial$probability_A
)


# 6. SUMMARY OF BOTH SAMPLES
# ============================================================

summarise_sample <- function(d, name) {
  
  data.frame(
    method = name,
    n_items = nrow(d),
    unique_pairs = length(unique(d$occupation_pair)),
    mean_prior_A = mean(d$probability_A),
    sd_prior_A = sd(d$probability_A),
    mean_prior_only_accuracy = mean(d$prior_only_accuracy),
    mean_expected_accuracy = mean(d$expected_accuracy),
    min_expected_accuracy = min(d$expected_accuracy),
    max_expected_accuracy = max(d$expected_accuracy)
  )
}

summary_results <- rbind(
  summarise_sample(random, "Random"),
  summarise_sample(spatial, "Spatial")
)

cat("\nEXPECTED ACCURACY SUMMARY\n")
print(summary_results, row.names = FALSE)

cat("\nMean expected Bayesian accuracy (%):\n")

print(
  data.frame(
    method = summary_results$method,
    accuracy_percent = round(
      100 * summary_results$mean_expected_accuracy, 2
    )
  ),
  row.names = FALSE
)


# 7. EXPECTED ACCURACY BY PRIOR RANGE
# ============================================================

bin_summary <- function(d, name) {
  
  result <- data.frame(
    method = name,
    probability_range = labels,
    n = integer(length(labels)),
    mean_prior_accuracy = rep(NA_real_, length(labels)),
    mean_bayesian_accuracy = rep(NA_real_, length(labels))
  )
  
  for (i in seq_along(labels)) {
    
    z <- d[
      !is.na(d$probability_range) &
        as.character(d$probability_range) == labels[i],
      ,
      drop = FALSE
    ]
    
    result$n[i] <- nrow(z)
    
    if (nrow(z) > 0) {
      
      result$mean_prior_accuracy[i] <- mean(
        z$prior_only_accuracy
      )
      
      result$mean_bayesian_accuracy[i] <- mean(
        z$expected_accuracy
      )
    }
  }
  
  result
}

accuracy_by_bin <- rbind(
  bin_summary(random, "Random"),
  bin_summary(spatial, "Spatial")
)

cat("\nEXPECTED ACCURACY BY PRIOR RANGE\n")
print(accuracy_by_bin, row.names = FALSE)


# 8. SAVE CSV RESULTS
# ============================================================

write.csv(
  prior_counts,
  file.path(out, "prior_probability_counts.csv"),
  row.names = FALSE
)

write.csv(
  summary_results,
  file.path(out, "expected_accuracy_summary.csv"),
  row.names = FALSE
)

write.csv(
  accuracy_by_bin,
  file.path(out, "expected_accuracy_by_prior_range.csv"),
  row.names = FALSE
)

write.csv(
  random,
  file.path(out, "random_sample_with_accuracy.csv"),
  row.names = FALSE
)

write.csv(
  spatial,
  file.path(out, "spatial_sample_with_accuracy.csv"),
  row.names = FALSE
)


# 9. PLOTS
# ============================================================

pdf(
  file.path(out, "prior_and_expected_accuracy_plots.pdf"),
  width = 11,
  height = 8,
  useDingbats = FALSE
)

# ------------------------------------------------------------
# PLOT 1: PRIOR PROBABILITY DISTRIBUTIONS
# ------------------------------------------------------------

par(mfrow = c(1, 2), mar = c(7, 4, 3, 1))

ymax <- max(prior_counts$random, prior_counts$spatial) * 1.1

barplot(
  prior_counts$random,
  names.arg = labels,
  las = 2,
  col = "darkcyan",
  ylim = c(0, ymax),
  main = "Random sample",
  xlab = "",
  ylab = "Number of items"
)

barplot(
  prior_counts$spatial,
  names.arg = labels,
  las = 2,
  col = "darkcyan",
  ylim = c(0, ymax),
  main = "Spatially balanced sample",
  xlab = "",
  ylab = "Number of items"
)


# ------------------------------------------------------------
# PLOT 2: SCATTERPLOTS OF PRIOR VS TYPICALITY
# ------------------------------------------------------------

par(mfrow = c(1, 2), mar = c(5, 4, 3, 1))

plot_prior <- function(d, title) {
  
  plot(
    100 * d$probability_A,
    (d$score_A + d$score_B) / 2,
    pch = 16,
    cex = 0.8,
    col = "darkcyan",
    xlim = c(25, 75),
    ylim = c(0, 100),
    xlab = "Prior probability of A (%)",
    ylab = "Average typicality",
    main = title
  )
  
  abline(v = 50, lty = 2, col = "grey60")
}

plot_prior(random, "Random sample")
plot_prior(spatial, "Spatially balanced sample")


# ------------------------------------------------------------
# PLOT 3: TYPICALITY BUBBLE SCATTERPLOTS
# ------------------------------------------------------------

# Dot size shows strength of prior preference.
# Larger dots = further from 50/50.

par(mfrow = c(1, 2), mar = c(5, 4, 3, 1))

plot_bubbles <- function(d, title) {
  
  strength <- abs(d$probability_A - 0.5) / 0.25
  
  dot_size <- 0.5 + 1.5 * strength
  
  plot(
    d$score_A / 100,
    d$score_B / 100,
    pch = 16,
    cex = dot_size,
    col = adjustcolor("darkcyan", 0.65),
    xlim = c(0, 1),
    ylim = c(0, 1),
    asp = 1,
    xlab = "Typicality of occupation A",
    ylab = "Typicality of occupation B",
    main = title
  )
  
  abline(0, 1, lty = 2, col = "grey60")
}

plot_bubbles(random, "Random sample")
plot_bubbles(spatial, "Spatially balanced sample")


# ------------------------------------------------------------
# PLOT 4: EXPECTED ACCURACY BY PRIOR PROBABILITY
# ------------------------------------------------------------

prior_grid <- seq(0.25, 0.75, length.out = 251)

accuracy_curve <- expected_accuracy(prior_grid)

prior_only_curve <- pmax(
  prior_grid,
  1 - prior_grid
)

par(mfrow = c(1, 1), mar = c(5, 5, 3, 2))

plot(
  100 * prior_grid,
  100 * accuracy_curve,
  type = "l",
  lwd = 2,
  col = "darkcyan",
  ylim = c(45, 85),
  xlab = "Prior probability of A (%)",
  ylab = "Expected accuracy (%)",
  main = "Expected accuracy across prior probabilities"
)

lines(
  100 * prior_grid,
  100 * prior_only_curve,
  col = "grey40",
  lty = 2,
  lwd = 2
)

abline(v = 50, lty = 3, col = "grey70")

legend(
  "top",
  c("Bayesian: prior + six advisers", "Prior only"),
  col = c("darkcyan", "grey40"),
  lty = c(1, 2),
  lwd = 2,
  bty = "n"
)


# ------------------------------------------------------------
# PLOT 5: ACTUAL SAMPLED EXPECTED ACCURACY
# ------------------------------------------------------------

par(mfrow = c(1, 2), mar = c(5, 4, 3, 1))

plot_sample_accuracy <- function(d, title) {
  
  plot(
    100 * d$probability_A,
    100 * d$expected_accuracy,
    pch = 16,
    cex = 0.7,
    col = "darkcyan",
    xlim = c(25, 75),
    ylim = c(65, 80),
    xlab = "Prior probability of A (%)",
    ylab = "Expected accuracy (%)",
    main = title
  )
  
  abline(
    h = 100 * mean(d$expected_accuracy),
    lty = 2,
    col = "grey40"
  )
}

plot_sample_accuracy(random, "Random sample")
plot_sample_accuracy(spatial, "Spatially balanced sample")


# ------------------------------------------------------------
# PLOT 6: EXPECTED ACCURACY HISTOGRAMS
# ------------------------------------------------------------

par(mfrow = c(1, 2), mar = c(5, 4, 3, 1))

accuracy_breaks <- seq(60, 85, 1)

hist(
  100 * random$expected_accuracy,
  breaks = accuracy_breaks,
  col = "darkcyan",
  border = "white",
  xlim = c(60, 85),
  main = "Random sample",
  xlab = "Expected Bayesian accuracy (%)"
)

hist(
  100 * spatial$expected_accuracy,
  breaks = accuracy_breaks,
  col = "darkcyan",
  border = "white",
  xlim = c(60, 85),
  main = "Spatially balanced sample",
  xlab = "Expected Bayesian accuracy (%)"
)

invisible(dev.off())


# 10. FINAL OUTPUT
# ============================================================

cat("\nANALYSIS COMPLETE\n")
cat("-----------------------------\n")

cat("Random sample: 240 items\n")
cat("Spatial sample: 240 items\n")

cat(
  "\nRandom expected accuracy:",
  round(100 * mean(random$expected_accuracy), 2),
  "%\n"
)

cat(
  "Spatial expected accuracy:",
  round(100 * mean(spatial$expected_accuracy), 2),
  "%\n"
)

cat(
  "\nDifference (spatial - random):",
  round(
    100 * (
      mean(spatial$expected_accuracy) -
        mean(random$expected_accuracy)
    ),
    2
  ),
  "percentage points\n"
)

cat(
  "\nAll results saved in:\n",
  normalizePath(out),
  "\n"
)










# ============================================================
# BAYESIAN-OPTIMAL RESPONSES: OCCUPATION A VERSUS B
# ============================================================
# Based on the existing 240-item random and spatially balanced samples.
# Does not modify the original item CSV files.
# Six advisers, each guessing A or B, with reliabilities 50%, 55%, 65%.
#
# IMPORTANT: The NUMBER of advisers choosing A is not enough to uniquely
# determine the optimal response when their reliabilities differ.
# We therefore preserve the guess and reliability of every adviser.
#
# To give an interpretable example, the six adviser reliabilities below
# are FIXED at 50, 50, 55, 55, 65, 65%. This is an illustration, not a
# claim that every experimental trial has these reliabilities.
# ============================================================

# 1. FILE PATHS -------------------------------------------------------------
root <- path.expand(
  "~/Library/CloudStorage/OneDrive-QueenMaryUniversityofLondon/New Exp"
)

if (!dir.exists(root)) {
  cloud <- path.expand("~/Library/CloudStorage")
  drives <- list.dirs(cloud, full.names = TRUE, recursive = FALSE)
  drives <- drives[
    grepl("OneDrive", basename(drives), ignore.case = TRUE) &
      grepl("Queen|QMUL", basename(drives), ignore.case = TRUE)
  ]
  possible_roots <- c(
    file.path(drives, "New Exp"),
    file.path(drives, "Drive", "New Exp")
  )
  valid <- possible_roots[dir.exists(possible_roots)]
  if (!length(valid)) stop("Could not locate the Queen Mary OneDrive/New Exp folder.")
  root <- valid[1]
}

random_file <- file.path(
  root, "sampling_240_unique_pairs", "experiment_items_240.csv"
)
spatial_file <- file.path(
  root, "sampling_240_spatially_balanced", "experiment_items_240.csv"
)
out <- file.path(root, "sampling_optimal_occupation_responses")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# 2. BAYESIAN UPDATE ---------------------------------------------------------
# log posterior odds(A/B) = log prior odds(A/B) +
#   sum_over_advisers[+log(r/(1-r)) if adviser says A,
#                     -log(r/(1-r)) if adviser says B]
#
# 50%-reliable advice contributes exactly ZERO evidence.
# Posterior A is also the optimal 0-100 slider estimate if the
# slider asks for the probability of occupation A.
# If the slider asks for occupation B, use 100*(1-posterior_A).

optimal_response <- function(prior_A, guesses, reliabilities) {
  stopifnot(
    length(guesses) == 6L,
    length(reliabilities) == 6L,
    all(guesses %in% c("A", "B")),
    all(reliabilities %in% c(0.50, 0.55, 0.65)),
    length(prior_A) == 1L, is.finite(prior_A),
    prior_A > 0, prior_A < 1
  )
  evidence <- sum(ifelse(guesses == "A", 1, -1) * qlogis(reliabilities))
  posterior_A <- plogis(qlogis(prior_A) + evidence)
  data.frame(
    prior_A = prior_A,
    n_guess_A = sum(guesses == "A"),
    n_guess_B = sum(guesses == "B"),
    n_A_50 = sum(guesses == "A" & reliabilities == 0.50),
    n_A_55 = sum(guesses == "A" & reliabilities == 0.55),
    n_A_65 = sum(guesses == "A" & reliabilities == 0.65),
    n_B_50 = sum(guesses == "B" & reliabilities == 0.50),
    n_B_55 = sum(guesses == "B" & reliabilities == 0.55),
    n_B_65 = sum(guesses == "B" & reliabilities == 0.65),
    posterior_A = posterior_A,
    posterior_B = 1 - posterior_A,
    optimal_choice = if (posterior_A > 0.5) "A" else
      if (posterior_A < 0.5) "B" else "Tie",
    optimal_slider_A = 100 * posterior_A,
    optimal_slider_B = 100 * (1 - posterior_A)
  )
}

# 3. ALL 64 POSSIBLE GUESS COMBINATIONS --------------------------------------
# Fixed illustrative reliability layout; adviser order is not relevant
# to the ideal observer under conditional independence.
reliabilities <- c(0.50, 0.50, 0.55, 0.55, 0.65, 0.65)
guess_matrix <- as.matrix(expand.grid(rep(list(c("A", "B")), 6)))
colnames(guess_matrix) <- paste0("adviser", 1:6, "_guess")

scenario_table <- function(prior_A) {
  rows <- lapply(seq_len(nrow(guess_matrix)), function(i) {
    g <- guess_matrix[i, ]
    cbind(
      as.data.frame(as.list(setNames(as.character(g), colnames(guess_matrix))), stringsAsFactors = FALSE),
      optimal_response(prior_A, g, reliabilities)
    )
  })
  do.call(rbind, rows)
}

# 4. CLEAR EXAMPLE: ONE PRIOR -----------------------------------------------
example_prior_A <- 0.60  # Change this to 0.25 ... 0.75 as desired.
example <- scenario_table(example_prior_A)
example <- example[order(example$n_guess_A, example$posterior_A), ]
rownames(example) <- NULL
write.csv(example,
          file.path(out, "all_64_six_adviser_scenarios_prior_60.csv"),
          row.names = FALSE)

cat("\nEXAMPLE: Prior = 60% A, 40% B\n")
cat("Adviser reliabilities:", paste0(100*reliabilities, "%", collapse = ", "), "\n")
print(example[, c("n_guess_A", "n_guess_B", "n_A_55", "n_A_65",
                  "posterior_A", "optimal_choice")], row.names = FALSE)

# 5. RESULTS FOR EVERY ITEM IN EACH EXISTING 240-ITEM SAMPLE -----------------
# For each item, retain its ACTUAL prior, then consider all 64 adviser
# guess combinations for this illustrative reliability arrangement.

load_and_evaluate <- function(filename, method) {
  if (!file.exists(filename)) {
    warning("Missing sample file: ", filename)
    return(NULL)
  }
  d <- read.csv(filename, stringsAsFactors = FALSE)
  if (!"probability_A" %in% names(d)) {
    stop("Sample file is missing probability_A: ", filename)
  }
  stopifnot(nrow(d) == 240L,
            all(is.finite(d$probability_A)),
            all(d$probability_A >= 0.25 & d$probability_A <= 0.75))
  item_id <- if ("item_id" %in% names(d)) d$item_id else seq_len(nrow(d))
  results <- do.call(rbind, lapply(seq_len(nrow(d)), function(i) {
    x <- scenario_table(d$probability_A[i])
    x$item_index <- i
    x$item_id <- item_id[i]
    x$method <- method
    x
  }))
  rownames(results) <- NULL
  results
}

random_results <- load_and_evaluate(random_file, "Random")
spatial_results <- load_and_evaluate(spatial_file, "Spatially balanced")
if (!is.null(random_results)) {
  write.csv(random_results, file.path(out, "random_optimal_responses.csv"),
            row.names = FALSE)
}
if (!is.null(spatial_results)) {
  write.csv(spatial_results, file.path(out, "spatial_optimal_responses.csv"),
            row.names = FALSE)
}

# 6. PLOTS ------------------------------------------------------------------
# Plot the average of the 64 possible illustrative cases, grouped by how
# many advisers guess A. Shaded/vertical ranges are min-max across
# configurations of WHICH advisers (and reliabilities) guessed A.
# These are NOT simulated behavioural responses or expected accuracies.

summarise_counts <- function(prior_A) {
  d <- scenario_table(prior_A)
  do.call(rbind, lapply(0:6, function(k) {
    z <- d[d$n_guess_A == k, ]
    data.frame(prior_A = prior_A, n_guess_A = k,
               mean_posterior_A = mean(z$posterior_A),
               min_posterior_A = min(z$posterior_A),
               max_posterior_A = max(z$posterior_A),
               fraction_optimal_A = mean(z$optimal_choice == "A"),
               n_sequences = nrow(z))
  }))
}

prior_examples <- c(0.30, 0.40, 0.50, 0.60, 0.70)
summary_counts <- do.call(rbind, lapply(prior_examples, summarise_counts))
write.csv(summary_counts,
          file.path(out, "optimal_response_by_number_of_A_guesses.csv"),
          row.names = FALSE)

pdf(file.path(out, "bayesian_optimal_response_plots.pdf"),
    width = 11, height = 8, useDingbats = FALSE)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3.2, 1))
for (p in prior_examples) {
  z <- summary_counts[summary_counts$prior_A == p, ]
  plot(z$n_guess_A, 100*z$mean_posterior_A,
       type = "b", pch = 16, lwd = 2, ylim = c(0, 100), xlim = c(0, 6),
       xlab = "Number of advisers guessing A (out of 6)",
       ylab = "Optimal probability of A (%)",
       main = paste0("Prior: ", 100*p, "% A"))
  segments(z$n_guess_A, 100*z$min_posterior_A,
           z$n_guess_A, 100*z$max_posterior_A, lwd = 2)
  abline(h = 50, lty = 2, col = "grey50")
  points(z$n_guess_A, 100*z$mean_posterior_A, pch = 16)
}
plot.new()
text(0.5, 0.7, "Each point: average Bayesian posterior", cex = 1.1)
text(0.5, 0.55, "Vertical bars: range across which advisers guessed A", cex = 0.9)
text(0.5, 0.4, "Above 50%: choose A; below 50%: choose B", cex = 0.9)
text(0.5, 0.25, "50%-reliable advisers contribute no evidence", cex = 0.9)
dev.off()

cat("\nFiles saved to:\n", out, "\n")
cat("\nTo evaluate ONE ACTUAL trial, use e.g.:\n")
print(optimal_response(0.60,
                       guesses = c("A", "B", "A", "B", "A", "B"),
                       reliabilities = c(.50, .50, .55, .55, .65, .65)))

# 7. EXPLICIT RELIABILITY, ADVISER COUNTS, AND PRIOR CONGRUENCE --------------
# The six source reliabilities are fixed at 50,50,55,55,65,65 across
# all 64 guess assignments. For a given number of A guesses, different
# assignments can yield DIFFERENT optimal posteriors.
# These are theoretical examples, not participant data or expected accuracy.

# Helper: show one plot in PDF and PNG without relying on ggplot2.
render_plot <- function(filename, plot_fun, width = 10, height = 6.5) {
  pdf(file.path(out, paste0(filename, ".pdf")), width = width,
      height = height, useDingbats = FALSE)
  plot_fun()
  dev.off()
  png(file.path(out, paste0(filename, ".png")), width = width,
      height = height, units = "in", res = 200)
  plot_fun()
  dev.off()
}

# PLOT A: Number guessing A (0 to 6), explicitly showing WHO agrees.
# Colours = number of 65%-reliable sources predicting A (0,1,2).
# Symbols = number of 55%-reliable sources predicting A (0,1,2).
# Multiple points at the same x are distinct evidence combinations.
show_all_assignments <- function() {
  old <- par(no.readonly = TRUE); on.exit(par(old))
  par(mfrow = c(1, 2), mar = c(5.2, 5.1, 3.2, 1.1), oma = c(0, 0, 1, 0))
  colours <- c("#B65A20", "#397D9E", "#225F38")
  symbols <- c(15, 16, 17)
  for (p in c(0.40, 0.60)) {
    d <- scenario_table(p)
    # Small fixed offsets prevent repeated points overlapping exactly.
    x <- d$n_guess_A + (d$n_A_55 - 1) * 0.085 +
      (d$n_A_65 - 1) * 0.025
    plot(x, 100 * d$posterior_A, xlim = c(-0.3, 6.3),
         ylim = c(10, 90), xaxt = "n", pch = symbols[d$n_A_55 + 1],
         col = colours[d$n_A_65 + 1], cex = 1.05,
         xlab = "Number of advisers predicting A (out of 6)",
         ylab = "Bayesian posterior P(A) (%)",
         main = paste0("Prior: ", 100*p, "% A"))
    axis(1, at = 0:6)
    abline(h = 50, lty = 2, col = "grey50")
  }
  mtext("Same vote count can give different optimal responses", outer = TRUE,
        line = -0.2, cex = 1.02)
  par(xpd = NA)
  legend("topleft", inset = c(-1.02, -0.06), bty = "n", cex = 0.74,
         title = "Number of 65% advisers voting A",
         legend = c("0", "1", "2"), col = colours, pch = 16)
  # Legend directly in left panel instead of off-plot in saved files:
  par(xpd = FALSE)
  mtext("Point colour: # of 65% advisers voting A; point shape: # of 55% advisers voting A (square=0, circle=1, triangle=2)",
        side = 1, outer = TRUE, line = -1, cex = 0.68)
}

# Use a slightly taller stand-alone plot, with explicit separate legend at bottom.
show_all_assignments <- function() {
  old <- par(no.readonly = TRUE); on.exit(par(old))
  layout(matrix(c(1,2,3,3), nrow=2, byrow=TRUE), heights=c(5,1.5))
  colours <- c("#B65A20", "#397D9E", "#225F38")
  symbols <- c(15, 16, 17)
  for (p in c(0.40, 0.60)) {
    par(mar = c(4.7,5.1,3,1))
    d <- scenario_table(p)
    x <- d$n_guess_A + (d$n_A_55 - 1) * 0.085 +
      (d$n_A_65 - 1) * 0.025
    plot(x, 100*d$posterior_A, xlim=c(-0.3,6.3), ylim=c(10,90),
         xaxt="n", pch=symbols[d$n_A_55+1], col=colours[d$n_A_65+1],
         cex=1.05, xlab="Number of advisers predicting A (out of 6)",
         ylab="Optimal posterior P(A) (%)",
         main=paste0("Prior = ",100*p,"% occupation A"))
    axis(1, at=0:6)
    abline(h=50, lty=2, col="grey55")
  }
  par(mar=c(0,0,0,0)); plot.new()
  legend("center", legend=c("0 at 65%", "1 at 65%", "2 at 65%",
                            "0 at 55%", "1 at 55%", "2 at 55%"),
         col=c(colours,rep("grey25",3)),
         pch=c(rep(16,3),symbols), ncol=3, cex=0.95, bty="n",
         title="Colour = number of 65%-reliable A advisers; shape = number of 55%-reliable A advisers")
}
render_plot("01_all_vote_counts_with_reliability", show_all_assignments,
            width=12, height=7.8)

# PLOT B: Hold NUMBER of advisers predicting A at four.
# There are choose(6,4) = 15 distinct assignments with fixed reliability.
# This isolates how assignment of reliability changes optimal probability.
four_A <- rbind(
  transform(subset(scenario_table(0.40), n_guess_A == 4),
            prior_label="Prior 40% A"),
  transform(subset(scenario_table(0.60), n_guess_A == 4),
            prior_label="Prior 60% A")
)
write.csv(four_A, file.path(out,"four_A_two_B_reliability_combinations.csv"),
          row.names=FALSE)

show_four_A <- function() {
  old <- par(no.readonly=TRUE); on.exit(par(old))
  par(mar=c(5.6,5.2,3.8,1.5))
  x <- four_A$n_A_65 + ifelse(four_A$prior_A == 0.40, -0.09, 0.09) +
    (four_A$n_A_55-1)*0.035
  plot(x, 100*four_A$posterior_A,
       xlim=c(-0.35,2.35), ylim=c(20,90), xaxt="n",
       col=ifelse(four_A$prior_A==0.40,"#B65A20","#225F84"),
       pch=c(15,16,17)[four_A$n_A_55+1], cex=1.5,
       xlab="Number of 65%-reliable advisers predicting A (out of 2)",
       ylab="Optimal posterior P(A) (%)",
       main="Exactly 4 advisers predict A and 2 predict B")
  axis(1, at=0:2)
  abline(h=50, lty=2, col="grey60")
  legend("topleft",c("Prior: 40% A", "Prior: 60% A"),
         col=c("#B65A20","#225F84"),pch=16,bty="n")
  legend("bottomright",c("0 of the 55% advisers predict A",
                         "1 of the 55% advisers predicts A",
                         "2 of the 55% advisers predict A"),
         pch=c(15,16,17),col="grey35",bty="n",cex=.77)
}
render_plot("02_four_A_two_B_reliability_matters",show_four_A)

# PLOT C: Exact 4 A / 2 B with TWO controlled evidence conditions:
# A-strong: A at 65,65,50,50; B at 55,55.
# A-weak:   A at 55,55,50,50; B at 65,65.
# Both have four A guesses and EXACTLY the same six reliabilities.
# Compare different priors to see agreement vs conflict.
g_strong_A <- c("A", "A", "B", "B", "A", "A")
g_weak_A   <- c("A", "A", "A", "A", "B", "B")
prior_grid <- seq(.25,.75,by=.005)
posterior_strong <- vapply(prior_grid,function(p)
  optimal_response(p,g_strong_A,reliabilities)$posterior_A,numeric(1))
posterior_weak <- vapply(prior_grid,function(p)
  optimal_response(p,g_weak_A,reliabilities)$posterior_A,numeric(1))

prior_comparison <- data.frame(
  prior_A=prior_grid,
  posterior_A_stronger_A_advisers=posterior_strong,
  posterior_A_weaker_A_advisers=posterior_weak,
  prior_agrees_with_A_majority=prior_grid>0.5
)
write.csv(prior_comparison,file.path(out,"prior_agreement_vs_conflict.csv"),
          row.names=FALSE)

show_prior_agreement <- function() {
  old <- par(no.readonly=TRUE); on.exit(par(old))
  par(mar=c(5.1,5.4,3.8,1.2))
  plot(100*prior_grid,100*posterior_strong,type="n",ylim=c(0,100),
       xlim=c(25,75),xlab="Prior probability of A (%)",
       ylab="Bayesian posterior P(A) (%)",
       main="4 predict A, 2 predict B: agreement with prior")
  usr <- par("usr")
  rect(25,usr[3],50,usr[4],col=adjustcolor("#CD8954",alpha.f=.12),border=NA)
  rect(50,usr[3],75,usr[4],col=adjustcolor("#548F62",alpha.f=.12),border=NA)
  abline(h=50,v=50,lty=3,col="grey55")
  lines(100*prior_grid,100*posterior_strong,lwd=2.8,col="#225F38")
  lines(100*prior_grid,100*posterior_weak,lwd=2.8,col="#B65A20")
  lines(100*prior_grid,100*prior_grid,lty=2,lwd=1.3,col="grey45")
  text(36,95,"Prior favours B",cex=.89)
  text(64,95,"Prior favours A",cex=.89)
  legend("topleft",inset=c(0,.11),bty="n",cex=.88,
         legend=c("4 A votes: 2 at 65%, 2 at 50%",
                  "4 A votes: 2 at 55%, 2 at 50%",
                  "Prior only (no advice)"),
         col=c("#225F38","#B65A20","grey45"),
         lty=c(1,1,2),lwd=c(2.8,2.8,1.3))
}
render_plot("03_prior_agreement_disagreement",show_prior_agreement)

# Print specific worked examples (pA=40%,50%,60%) and export.
worked_cases <- do.call(rbind,lapply(c(.40,.50,.60),function(p) {
  a <- optimal_response(p,g_strong_A,reliabilities)
  b <- optimal_response(p,g_weak_A,reliabilities)
  a$condition <- "4 A, 2 B: A at 65% and 50%"
  b$condition <- "4 A, 2 B: A at 55% and 50%"
  rbind(a,b)
}))
write.csv(worked_cases,file.path(out,"worked_optimal_response_examples.csv"),
          row.names=FALSE)
cat("\nFOUR A vs TWO B: explicit reliability and prior comparison\n")
print(worked_cases[,c("prior_A","condition","posterior_A","optimal_choice")],
      row.names=FALSE)
cat("\nNew plots: 01_all_vote_counts_with_reliability,",
    "02_four_A_two_B_reliability_matters,",
    "03_prior_agreement_disagreement (each as PDF and PNG)\n")













# SIMULATED TYPICALITY, ADVISER RELIABILITY AND BAYESIAN ACCURACY
# Base R only. No input files, packages, spreadsheets or fitted parameters.
# Run the whole script. Output: one PDF containing seven pages of plots.
# The simulated grid is an idealised design, not the real occupation inventory.
# A 65% prior does NOT automatically give 80% accuracy: reliability matters.

# 1. SETTINGS ---------------------------------------------------------------
set.seed(123)
output_folder <- file.path(path.expand("~"), "Desktop", "Bayesian_sampling_plots")
dir.create(output_folder, recursive = TRUE, showWarnings = FALSE)
pdf_file <- file.path(output_folder, "Bayesian_sampling_explained.pdf")

scores <- seq(5, 95, by = 5)  # One artificial item at each A/B grid point.
prior_min <- 0.25
prior_max <- 0.75
n_items <- 240
n_datasets <- 500
n_simulations <- 50000       # Independent simulated trials per benchmark.
prior_values <- seq(0.25, 0.75, by = 0.005)
red <- "#C85155"
blue <- "#3679B8"
teal <- "#008B8B"

# A = 1; B = 0. Six columns = six advisers, each row = a prediction pattern.
guesses <- as.matrix(expand.grid(rep(list(0:1), 6)))
reliability_levels <- c(0.50, 0.55, 0.65)
all_reliabilities <- as.matrix(expand.grid(rep(list(reliability_levels), 6)))

# 2. EXACT PROBABILITIES ----------------------------------------------------
# For one reliability sequence, multiply six prediction probabilities.
# LA = P(predictions | A true); LB = P(predictions | B true).
# If unanimous predictions are excluded, normalise within each reliability
# sequence AND true occupation. This matches redrawing guesses while keeping
# the already-drawn truth and reliabilities fixed.
make_model <- function(reliabilities, exclude_same_reliability = FALSE,
                       exclude_unanimous_predictions = FALSE) {
  reliabilities <- as.matrix(reliabilities)
  if (exclude_same_reliability) {
    keep <- apply(reliabilities, 1, function(r) !all(r == r[1]))
    reliabilities <- reliabilities[keep, , drop = FALSE]
  }
  g <- guesses
  if (exclude_unanimous_predictions) {
    g <- g[rowSums(g) > 0 & rowSums(g) < 6, , drop = FALSE]
  }
  nr <- nrow(reliabilities)
  ng <- nrow(g)
  stopifnot(nr > 0, ng > 0, ncol(reliabilities) == 6)
  LA <- matrix(0, nr, ng)
  LB <- matrix(0, nr, ng)
  for (i in 1:nr) {
    la <- rep(1, ng)
    lb <- rep(1, ng)
    for (k in 1:6) {
      r <- reliabilities[i, k]
      la <- la * ifelse(g[, k] == 1, r, 1 - r)
      lb <- lb * ifelse(g[, k] == 0, r, 1 - r)
    }
    LA[i, ] <- la / sum(la)
    LB[i, ] <- lb / sum(lb)
  }
  stopifnot(max(abs(rowSums(LA) - 1)) < 1e-10,
            max(abs(rowSums(LB) - 1)) < 1e-10)
  list(LA = LA, LB = LB, n_rel = nr)
}

# Exact optimal accuracy: choose the more probable answer in each situation.
# p*LA and (1-p)*LB already include the probabilities of the predictions.
# Divide by n_rel because retained reliability sequences are equally likely.
expected_accuracy <- function(priors, model) {
  result <- numeric(length(priors))
  for (j in seq_along(priors)) {
    p <- priors[j]
    result[j] <- sum(pmax(p * model$LA, (1 - p) * model$LB)) / model$n_rel
  }
  result
}

# Posterior for a SPECIFIC sequence (not accuracy averaged across sequences).
# Signed log evidence matches the normative version of compute_evidence():
# alpha=alpha0=1; beta=beta0=lambda=0; prior supplied by the item.
posterior_A <- function(priors, predictions, reliabilities) {
  signed_evidence <- sum((2 * predictions - 1) * qlogis(reliabilities))
  plogis(qlogis(priors) + signed_evidence)
}

# Baseline includes all 729 reliability sequences and all 64 predictions.
# Separate comparisons below show the two different exclusion rules.
mixed <- make_model(all_reliabilities)
no_same <- make_model(all_reliabilities, exclude_same_reliability = TRUE)
no_unanimous <- make_model(all_reliabilities,
                           exclude_unanimous_predictions = TRUE)
two_each <- make_model(matrix(c(.50, .50, .55, .55, .65, .65), nrow = 1))
all_50 <- make_model(matrix(rep(.50, 6), nrow = 1))
all_55 <- make_model(matrix(rep(.55, 6), nrow = 1))
all_65 <- make_model(matrix(rep(.65, 6), nrow = 1))

# Basic mathematical checks.
stopifnot(mixed$n_rel == 729, no_same$n_rel == 726)
stopifnot(abs(expected_accuracy(.5, all_50) - .5) < 1e-10)
stopifnot(abs(expected_accuracy(.65, all_50) - .65) < 1e-10)
stopifnot(abs(expected_accuracy(.65, all_65) - .800154265625) < 1e-9)
stopifnot(max(abs(expected_accuracy(prior_values, mixed) -
                    expected_accuracy(1 - prior_values, mixed))) < 1e-10)

# 3. SIMULATED TYPICALITY GRID ----------------------------------------------
grid <- expand.grid(score_A = scores, score_B = scores)
grid$prior_A <- grid$score_A / (grid$score_A + grid$score_B)
grid$eligible <- grid$prior_A >= prior_min & grid$prior_A <= prior_max
eligible <- grid[grid$eligible, ]
# Each retained point has equal weight: perfect coverage of this finite grid.
eligible$accuracy <- expected_accuracy(eligible$prior_A, mixed)
eligible$prior_only <- pmax(eligible$prior_A, 1 - eligible$prior_A)
grid_mean <- mean(eligible$accuracy)

# Repeated 240-item samples from this artificial grid, WITH replacement.
# Replacement is intentional: this is a hypothetical sampling experiment,
# not the unique-occupation-pair selection algorithm used for real items.
sample_means <- numeric(n_datasets)
sample_neutral <- numeric(n_datasets)
for (i in 1:n_datasets) {
  selected <- sample(1:nrow(eligible), n_items, replace = TRUE)
  sample_means[i] <- mean(eligible$accuracy[selected])
  p <- eligible$prior_A[selected]
  sample_neutral[i] <- sum(p >= .45 & p <= .55)
}

# Independent Monte Carlo check of the exact, unrestricted mixed benchmark.
# Generate truth, six reliabilities, six predictions, then make the MAP choice.
simulated_accuracy <- numeric(2)
benchmark_priors <- c(.50, .65)
for (j in 1:2) {
  p <- benchmark_priors[j]
  truth <- rbinom(n_simulations, 1, p)
  r <- matrix(sample(reliability_levels, n_simulations * 6, replace = TRUE),
              nrow = n_simulations, ncol = 6)
  predictions <- matrix(0, n_simulations, 6)
  for (k in 1:6) {
    correct <- runif(n_simulations) < r[, k]
    predictions[, k] <- ifelse(correct, truth, 1 - truth)
  }
  D <- qlogis(p) + rowSums((2 * predictions - 1) * qlogis(r))
  choice <- as.integer(D >= 0)  # Either choice is optimal at an exact tie.
  simulated_accuracy[j] <- mean(choice == truth)
}
exact_check <- expected_accuracy(benchmark_priors, mixed)
mc_se <- sqrt(exact_check * (1 - exact_check) / n_simulations)
stopifnot(all(abs(simulated_accuracy - exact_check) < 6 * mc_se))

# 4. PLOTTING HELPERS -------------------------------------------------------
page <- function(title, subtitle, rows = 1, columns = 2) {
  par(mfrow = c(rows, columns), mar = c(5, 5, 3, 1.5),
      oma = c(2, 0, 5, 0), cex.axis = 1.1, cex.lab = 1.15, las = 1)
  page_title <<- title
  page_subtitle <<- subtitle
}
finish_page <- function() {
  mtext(page_title, outer = TRUE, side = 3, line = 2.8, cex = 1.5, font = 2)
  mtext(page_subtitle, outer = TRUE, side = 3, line = 1, cex = .95)
}
colours <- colorRampPalette(c(blue, "#E7E7E7", red))(101)
colour_index <- function(p) 1 + round(100 * p)

pdf(pdf_file, width = 14, height = 9, pointsize = 12, useDingbats = FALSE)

# PAGE 1: What is a perfectly covered grid? ---------------------------------
page("1. An evenly covered typicality grid",
     "Artificial scores 5, 10, ..., 95. One item per grid point; retain priors between 25% and 75%.")
plot(grid$score_A, grid$score_B, pch = 16, cex = .7, col = "grey85",
     xlab = "Typicality of occupation A", ylab = "Typicality of occupation B",
     xlim = c(0, 100), ylim = c(0, 100), asp = 1,
     main = "Colour shows derived prior P(A)")
points(eligible$score_A, eligible$score_B, pch = 16, cex = .8,
       col = colours[colour_index(eligible$prior_A)])
abline(0, 1, lty = 2, col = "grey40")
legend("topleft", c("25%: favours B", "50%: equal", "75%: favours A", "Excluded"),
       pch = 16, col = c(colours[26], colours[51], colours[76], "grey85"),
       bty = "n", cex = .85)
hist(100 * eligible$prior_A, breaks = seq(25, 75, 5), col = teal,
     border = "white", xlab = "Derived prior probability of A (%)",
     main = "Even grid does not mean even priors", ylab = "Number of grid points")
mtext(paste(nrow(eligible), "eligible points. Priors = score A / (score A + score B)."),
      outer = TRUE, side = 1, line = .5)

finish_page()

# PAGE 2: Explicit adviser predictions and reliabilities --------------------
# The B-predicting advisers are ALWAYS 55%, so the A reliability comparison
# changes only advisers supporting A. Counts are always out of six.
page("2. Specific sequences: count, reliability and prior",
     "Y-axis is posterior P(A), not mean accuracy. B-predicting advisers stay at 55% reliability.", 2, 2)
for (n_A in c(4, 2)) {
  for (r_A in c(.55, .65)) {
    g <- c(rep(1, n_A), rep(0, 6 - n_A))
    r <- c(rep(r_A, n_A), rep(.55, 6 - n_A))
    q <- posterior_A(prior_values, g, r)
    plot(100 * prior_values, 100 * q, type = "n", ylim = c(0, 100),
         xlab = "Prior probability of A (%)", ylab = "Posterior probability of A (%)",
         main = paste0(n_A, " A at ", 100 * r_A, "%; ", 6 - n_A, " B at 55%"))
    rect(25, 0, 50, 100, col = adjustcolor(blue, .07), border = NA)
    rect(50, 0, 75, 100, col = adjustcolor(red, .07), border = NA)
    abline(h = 50, v = 50, col = "grey65", lty = 3)
    lines(100 * prior_values, 100 * prior_values, col = "grey50", lty = 2)
    lines(100 * prior_values, 100 * q, col = teal, lwd = 3)
    # Label each of the six adviser predictions and its reliability.
    xx <- seq(29, 71, length.out = 6)
    points(xx, rep(93, 6), pch = 15, cex = 2.2, col = ifelse(g == 1, red, blue))
    text(xx, rep(93, 6), ifelse(g == 1, "A", "B"), col = "white", cex = .65)
    text(xx, rep(84, 6), paste0(100 * r, "%"), cex = .65)
    points(c(35, 65), 100 * posterior_A(c(.35, .65), g, r), pch = 16, col = teal)
  }
}
mtext("Dashed diagonal: prior only. Below 50% prior favours B; above 50% favours A. Reliability-weighted advice may oppose the majority.",
      outer = TRUE, side = 1, line = .5, cex = .85)

finish_page()

# PAGE 3: Same ratio, same posterior even when both ratings are higher --------
page("3. Typicality, posterior and average accuracy",
     "Both-high and both-low ratings give identical predictions when their ratio is identical.")
example_g <- c(1, 1, 1, 1, 0, 0)
example_r <- c(.65, .65, .65, .65, .55, .55)
q_grid <- posterior_A(eligible$prior_A, example_g, example_r)
plot(eligible$score_A, eligible$score_B, pch = 15, cex = 1.1,
     col = colours[colour_index(q_grid)], asp = 1, xlim = c(0, 100), ylim = c(0, 100),
     xlab = "Typicality A", ylab = "Typicality B",
     main = "Posterior: four A at 65%, two B at 55%")
abline(0, 1, lty = 2)
legend("topleft", paste0(c(50, 75, 95), "% posterior A"), pch = 15,
       col = colours[colour_index(c(.5, .75, .95))], bty = "n", cex = .8)
plot(100 * eligible$prior_A, 100 * eligible$accuracy, pch = 16,
     col = adjustcolor(teal, .5), xlab = "Prior probability of A (%)",
     ylab = "Expected optimal accuracy (%)", ylim = c(50, 85),
     main = "Average across all adviser situations")
lines(100 * prior_values, 100 * pmax(prior_values, 1 - prior_values),
      lty = 2, col = "grey50", lwd = 2)
abline(h = 100 * grid_mean, lty = 3, col = teal)
legend("top", c("Prior + randomly drawn advisers", "Prior only",
                paste0("Grid mean: ", round(100 * grid_mean, 1), "%")),
       col = c(teal, "grey50", teal), lty = c(1, 2, 3), bty = "n", cex = .8)

finish_page()

# PAGE 4: Does a fixed 65% prior give 80% accuracy? ---------------------------
models <- list(all_55, mixed, two_each, all_65)
model_names <- c("Six 55% advisers", "Random 50/55/65%", "Two of each level", "Six 65% advisers")
model_colours <- c("#A57623", teal, "#7564A6", red)
benchmark <- matrix(0, 2, 4)
page("4. A fixed 65% prior: the adviser mix determines accuracy",
     "All predictions allowed here. These are hypothetical benchmarks, not a reconstruction of the old experiment.")
plot(100 * prior_values, rep(50, length(prior_values)), type = "n",
     ylim = c(50, 90), xlab = "Prior probability of A (%)",
     ylab = "Expected optimal accuracy (%)", main = "Each line specifies all six reliabilities")
for (i in 1:4) {
  lines(100 * prior_values, 100 * expected_accuracy(prior_values, models[[i]]),
        col = model_colours[i], lwd = 2.5, lty = i)
  benchmark[, i] <- 100 * expected_accuracy(c(.50, .65), models[[i]])
}
abline(v = 65, lty = 3, col = "grey50")
legend("bottomleft", model_names, col = model_colours, lty = 1:4, lwd = 2,
       bty = "n", cex = .8)
bp <- barplot(benchmark, beside = TRUE, ylim = c(0, 100),
              names.arg = c("Six 55%", "Random mix", "Two each", "Six 65%"),
              col = c("grey65", teal), ylab = "Expected optimal accuracy (%)",
              main = "No prior advantage versus 65% prior", cex.names = .85)
text(bp, benchmark + 3, paste0(round(benchmark, 1), "%"), cex = .8)
abline(h = c(70, 80), lty = 3, col = "grey70")
legend("topleft", c("50% prior", "65% prior"), fill = c("grey65", teal), bty = "n", cex = .85)

finish_page()

# PAGE 5: What the two exclusion rules actually do --------------------------
page("5. Reliability restrictions and prediction restrictions are different",
     "Uniform 50/55/65% draws. Excluding unanimous predictions keeps truth and reliabilities fixed while redrawing guesses.")
rule_models <- list(mixed, no_same, no_unanimous)
rule_names <- c("All 729 reliability sequences", "Exclude 3 identical-reliability sequences", "Exclude unanimous A/B predictions")
rule_colours <- c(teal, "#A57623", "#7564A6")
plot(100 * prior_values, rep(60, length(prior_values)), type = "n", ylim = c(60, 80),
     xlab = "Prior probability of A (%)", ylab = "Expected optimal accuracy (%)",
     main = "Compare the generative rules")
for (i in 1:3) lines(100 * prior_values, 100 * expected_accuracy(prior_values, rule_models[[i]]),
                     col = rule_colours[i], lty = i, lwd = 2)
legend("top", rule_names, col = rule_colours, lty = 1:3, lwd = 2, bty = "n", cex = .7)
base_curve <- expected_accuracy(prior_values, mixed)
plot(100 * prior_values, 100 * (expected_accuracy(prior_values, no_same) - base_curve),
     type = "l", col = rule_colours[2], lwd = 2, ylim = c(-1.5, .1),
     xlab = "Prior probability of A (%)", ylab = "Change from unrestricted accuracy (points)",
     main = "Small changes shown on a separate scale")
lines(100 * prior_values, 100 * (expected_accuracy(prior_values, no_unanimous) - base_curve),
      col = rule_colours[3], lwd = 2)
abline(h = 0, lty = 3)
legend("bottom", rule_names[2:3], col = rule_colours[2:3], lwd = 2, bty = "n", cex = .7)

finish_page()

# PAGE 6: Full grid versus repeated 240-item samples -------------------------
page("6. What does sampling 240 simulated items change?",
     "500 random samples WITH replacement from the eligible grid. This is not the real unique-pair sampling algorithm.")
hist(100 * sample_means, breaks = 20, col = teal, border = "white",
     xlab = "Mean expected accuracy across 240 items (%)", ylab = "Number of simulated samples",
     main = "Variation due to selecting different items")
abline(v = 100 * grid_mean, col = red, lwd = 2)
legend("topright", paste0("Full-grid mean: ", round(100 * grid_mean, 2), "%"),
       col = red, lwd = 2, bty = "n", cex = .85)
hist(sample_neutral, breaks = 20, col = teal, border = "white",
     xlab = "Number of items with 45-55% priors", ylab = "Number of simulated samples",
     main = "Near-neutral priors in a 240-item sample")
expected_neutral <- n_items * mean(eligible$prior_A >= .45 & eligible$prior_A <= .55)
abline(v = expected_neutral, col = red, lwd = 2)
mtext("Sampling changes the frequencies of priors; it does not change Bayesian accuracy at a fixed prior and adviser model.",
      outer = TRUE, side = 1, line = .5, cex = .9)

finish_page()

# PAGE 7: Distribution of posterior responses, weighted by occurrence -------
page("7. What final probabilities could an observer report?",
     "All 729 reliability sequences; posterior bins weighted by their occurrence probabilities, not counted equally.")
for (p in c(.50, .65)) {
  joint_A <- p * mixed$LA
  joint_B <- (1 - p) * mixed$LB
  q <- as.vector(joint_A / (joint_A + joint_B))
  weight <- as.vector(joint_A + joint_B) / mixed$n_rel
  stopifnot(abs(sum(weight) - 1) < 1e-10, abs(sum(weight * q) - p) < 1e-10)
  breaks <- seq(0, 1, .05)
  bin <- cut(q, breaks, include.lowest = TRUE, labels = FALSE)
  mass <- numeric(20)
  for (j in 1:20) mass[j] <- sum(weight[bin == j])
  plot(c(0, 100), c(0, 30), type = "n", xlab = "Posterior probability of A (%)",
       ylab = "Probability of landing in this bin (%)", main = paste0("Prior = ", 100 * p, "% A"))
  rect(100 * head(breaks, -1), 0, 100 * tail(breaks, -1), 100 * mass,
       col = teal, border = "white")
  abline(v = 50, lty = 2, col = "grey40")
  abline(v = 100 * p, lty = 3, col = red)
  legend("topleft", c("Choice boundary", "Prior"), col = c("grey40", red),
         lty = c(2, 3), bty = "n", cex = .8)
}
mtext("Below 50%: choose B. Above 50%: choose A. For any fixed sequence, optimal conditional accuracy is max(posterior, 1 - posterior).",
      outer = TRUE, side = 1, line = .5, cex = .8)

finish_page()
dev.off()

# Console only: no Excel or CSV exports.
cat("\nBenchmark accuracy (%):\n")
rownames(benchmark) <- c("Prior 50%", "Prior 65%")
colnames(benchmark) <- model_names
print(round(benchmark, 2))
cat("\nIndependent simulated trials check (%):\n")
print(data.frame(prior = benchmark_priors, exact = 100 * exact_check,
                 simulation = 100 * simulated_accuracy))
cat("\nPDF saved to:\n", normalizePath(pdf_file), "\n")
cat("The historical 70%/80% benchmark requires the old task's exact adviser-generation rules.\n")















# ================================================================
# STUDY 2: OPTIMISE REAL STIMULI -- 240 UNIQUE OCCUPATION PAIRS
# Source in RStudio; choose ORIGINAL Beucler database CSV.
# Exact prior quotas, global optimisation of 5 x 5 grid counts.
# No mean typicality restriction. Original data are never overwritten.
# ================================================================
# Once only, if needed: install.packages(c("highs", "Matrix"))
if (!requireNamespace("highs", quietly = TRUE) ||
    !requireNamespace("Matrix", quietly = TRUE)) {
  stop('Install packages first: install.packages(c("highs", "Matrix"))')
}
set.seed(20261203)
args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args)) args[1] else file.choose()
root <- path.expand("~/Library/CloudStorage/OneDrive-QueenMaryUniversityofLondon/New Exp")
if (!dir.exists(root)) root <- dirname(input)
out <- if (length(args) >= 2) args[2] else file.path(root, "sampling_240_optimised")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
N <- 240L
quota <- 24L
G <- 5L
seed <- 20261203L
# 1. CLEAN AND STANDARDISE (same rules as existing sampling scripts)
d <- read.csv(input, stringsAsFactors = FALSE, check.names = FALSE)
needed <- c("group1", "group2", "adjective", "score1_gpt4", "score2_gpt4")
stopifnot(all(needed %in% names(d)))
d$database_row <- seq_len(nrow(d))
for (k in needed[1:3]) d[[k]] <- trimws(d[[k]])
for (k in needed[4:5]) d[[k]] <- suppressWarnings(as.numeric(d[[k]]))
exclude <- c("sixteen year old", "hippy", "environmental activist")
d <- subset(d, complete.cases(d[needed]) & nzchar(group1) & nzchar(group2) &
              nzchar(adjective) & group1 != group2 &
              !tolower(group1) %in% exclude & !tolower(group2) %in% exclude &
              score1_gpt4 > 0 & score1_gpt4 <= 100 &
              score2_gpt4 > 0 & score2_gpt4 <= 100)
jobs <- sort(unique(c(d$group1, d$group2)), method = "radix")
first <- match(d$group1, jobs) < match(d$group2, jobs)
d$occupation_A <- ifelse(first, d$group1, d$group2)
d$occupation_B <- ifelse(first, d$group2, d$group1)
d$occupation_pair <- paste(d$occupation_A, d$occupation_B, sep = " / ")
d$score_A <- ifelse(first, d$score1_gpt4, d$score2_gpt4)
d$score_B <- ifelse(first, d$score2_gpt4, d$score1_gpt4)
if (anyDuplicated(d[c("occupation_A", "occupation_B", "adjective")]))
  stop("Duplicate pair/adjective combinations in original inventory; inspect before sampling.")
d$probability_A <- with(d, score_A / (score_A + score_B))
d <- d[d$probability_A >= .25 & d$probability_A <= .75, , drop = FALSE]
stopifnot(nrow(d) > 0, length(unique(d$occupation_pair)) >= N)
d$probability_B <- 1 - d$probability_A
d$probability_favoured <- pmax(d$probability_A, d$probability_B)
d$log_odds_A <- log(d$score_A / d$score_B)
d$stereotype_strength <- abs(d$log_odds_A)
d$typicality_difference <- abs(d$score_A - d$score_B)
d$population_base_rate_A <- d$population_base_rate_B <- 0.5
breaks <- seq(25, 75, by = 5)
labels <- c(paste0(breaks[1:9], "-<", breaks[2:10], "%"), "70-75%")
bin <- function(p) {
  x <- round(100*p, 10); x[x == 75] <- 75 - 1e-9
  cut(x, breaks, labels = labels, right = FALSE, include.lowest = TRUE)
}
cell <- function(a,b) pmin(G, floor(a/(100/G))+1L) + G*(pmin(G, floor(b/(100/G))+1L)-1L)
d$probability_range <- bin(d$probability_A)
d$spatial_cell <- cell(d$score_A, d$score_B)
d$typicality_region <- paste(ifelse(d$score_A >= 50, "A high", "A low"),
                             ifelse(d$score_B >= 50, "B high", "B low"), sep = " / ")
# Preserve old export's 10 x 10 diagnostic columns, in addition to 5 x 5 grid.
d$grid_A <- pmin(10L, floor(d$score_A/10)+1L)
d$grid_B <- pmin(10L, floor(d$score_B/10)+1L)
d$grid_cell <- d$grid_A + 10L*(d$grid_B-1L)
stopifnot(!anyNA(d$probability_range))
# 2. FEASIBILITY AND CANDIDATE REDUCTION
# Rows with same pair, prior bin and 5x5 cell are interchangeable for
# this objective. Retain a seeded random representative per combination.
# No information relevant to the specified optimisation is lost.
pair_names <- sort(unique(d$occupation_pair))
active <- sort(unique(d$spatial_cell))
B <- length(labels); P <- length(pair_names); C <- length(active)
cat("Eligible rows:", nrow(d), "\nUnique pairs:", P, "\nNonempty grid cells:", C, "\n")
capacity <- sapply(labels, function(z) length(unique(d$occupation_pair[d$probability_range == z])))
print(capacity)
if (any(capacity < quota)) stop("At least one bin contains fewer than 24 eligible unique pairs.")
ix <- sample.int(nrow(d))
key <- paste(d$occupation_pair[ix], d$probability_range[ix], d$spatial_cell[ix], sep = "\t")
can <- d[ix[!duplicated(key)], , drop = FALSE]
K <- nrow(can)
p <- match(can$occupation_pair, pair_names)
b <- as.integer(can$probability_range)
g <- match(can$spatial_cell, active)
# 3. MIXED INTEGER LINEAR OPTIMISATION
# x_i in {0,1} selects a candidate. Each pair <=1; each bin =24.
# Objective: minimise sum of squared counts across nonempty cells.
# Since sum(counts)=240, this also minimises sum((count-240/C)^2).
# Encode squared counts with incremental costs 1,3,5,... (linear model).
# Auxiliary slots may be continuous: at optimum, cheapest slots fill first.
cap <- sapply(seq_len(C), function(j) min(N, length(unique(p[g == j]))))
slot_cell <- rep(seq_len(C), cap)
slot_k <- sequence(cap)
M <- length(slot_k)
A <- Matrix::sparseMatrix(
  i = c(p, P+b, P+B+g, P+B+slot_cell),
  j = c(seq_len(K), seq_len(K), seq_len(K), K+seq_len(M)),
  x = c(rep(1, 3*K), rep(-1, M)),
  dims = c(P+B+C, K+M))
# No arbitrary tradeoff weights: exact quotas, then minimise grid imbalance.
sol <- highs::highs_solve(
  L = c(rep(0, K), 2*slot_k-1),
  lower = rep(0, K+M), upper = rep(1, K+M),
  A = A,
  lhs = c(rep(-Inf, P), rep(quota, B), rep(0, C)),
  rhs = c(rep(1, P), rep(quota, B), rep(0, C)),
  types = c(rep("I", K), rep("C", M)),
  maximum = FALSE,
  control = highs::highs_control(threads = 1L, time_limit = 180,
                                 mip_rel_gap = 0, log_to_console = TRUE))
cat("\nSolver status:", sol$status_message, "\n")
x <- sol$primal_solution
if (length(x) != K+M || any(!is.finite(x)) ||
    any(abs(x[seq_len(K)] - round(x[seq_len(K)])) > 1e-5)) {
  stop("No validated integer solution. Exact quotas may be infeasible or solver timed out.")
}
s <- can[which(x[seq_len(K)] > .5), , drop = FALSE]
if (nrow(s) != N || anyDuplicated(s$occupation_pair) ||
    any(as.integer(table(s$probability_range)) != quota))
  stop("Solver did not produce a feasible 240-item exact-quota solution. No sample exported.")
if (!identical(tolower(trimws(sol$status_message)), "optimal"))
  warning("Feasible sample obtained; global optimum not certified. See solver_status.txt.")
s <- s[sample.int(N), , drop = FALSE]
s$item_id <- sprintf("S%03d", seq_len(N))
cols <- c("item_id", "database_row", "occupation_pair", "occupation_A", "occupation_B", "adjective",
          "score_A", "score_B", "typicality_difference", "log_odds_A", "stereotype_strength",
          "population_base_rate_A", "population_base_rate_B", "probability_A", "probability_B",
          "probability_favoured", "probability_range", "typicality_region", "grid_A", "grid_B", "grid_cell", "spatial_cell")
s <- s[cols]
write.csv(s, file.path(out, "experiment_items_240.csv"), row.names = FALSE)
counts <- tabulate(match(s$spatial_cell, active), nbins=C)
writeLines(c(paste("Solver status:", sol$status_message), paste("Seed:", seed),
             paste("Squared cell counts:", sum(counts^2)),
             paste("Ideal mean count per eligible cell:", N/C),
             paste("Cell count range:", paste(range(counts), collapse=" to ")),
             capture.output(print(sol$info))), file.path(out, "solver_status.txt"))
# 4. COMPARE AGAINST THE EXISTING REAL SAMPLES (if available)
samples <- list(Optimised=s)
for (nm in c("Random", "Spatial")) {
  folder <- if (nm=="Random") "sampling_240_unique_pairs" else "sampling_240_spatially_balanced"
  f <- file.path(root, folder, "experiment_items_240.csv")
  if (file.exists(f)) {
    z <- read.csv(f, stringsAsFactors=FALSE)
    if (nrow(z)==N && all(c("occupation_pair","score_A","score_B","probability_A") %in% names(z)) &&
        !anyDuplicated(z$occupation_pair) && all(is.finite(z$probability_A)) &&
        all(z$probability_A >= .25 & z$probability_A <= .75)) {
      z$probability_range <- bin(z$probability_A)
      z$spatial_cell <- cell(z$score_A,z$score_B)
      samples[[nm]] <- z
    } else warning("Skipping incompatible existing sample: ", f)
  }
}
# 5. EXACT BAYESIAN EVALUATION (same six advisers and reliability levels)
# Main rule reproduces earlier comparison script: exclude all-identical
# reliability sequences, NOT unanimous guesses. Also evaluate alternatives.
r <- as.matrix(expand.grid(rep(list(c(.50,.55,.65)),6)))
guess <- as.matrix(expand.grid(rep(list(0:1),6)))
R <- r[rep(seq_len(nrow(r)), each=nrow(guess)),,drop=FALSE]
D <- guess[rep(seq_len(nrow(guess)), times=nrow(r)),,drop=FALSE]
la <- apply(ifelse(D==1,R,1-R),1,prod)
lb <- apply(ifelse(D==0,R,1-R),1,prod)
same <- apply(R,1,function(z) length(unique(z))==1L)
unanimous <- rowSums(D) %in% c(0,6)
rules <- list(Unrestricted=rep(TRUE,length(la)), Mixed=!same,
              Mixed_nonunanimous=!same & !unanimous)
posterior_breaks <- seq(0,1,.05)
metrics <- function(priors, keep) {
  # Conditional likelihood normalised separately for each correct job.
  # Valid for joint rejection of full reliability/guess sequence given truth.
  a <- la[keep]; b <- lb[keep]; a <- a/sum(a); b <- b/sum(b)
  ev <- log(a/b); ev[abs(ev)<1e-10] <- 0
  res <- vapply(priors,function(p) {
    mass <- p*a+(1-p)*b; post <- p*a/mass
    S <- qlogis(p); if(abs(S)<1e-10) S <- 0
    con <- S*ev < -1e-10
    over <- con & S*(S+ev) < -1e-10
    h <- rowsum(matrix(mass,ncol=1), cut(post,posterior_breaks,include.lowest=TRUE,labels=FALSE),reorder=FALSE)
    hist <- numeric(20); hist[as.integer(rownames(h))] <- h[,1]
    c(prior_only=max(p,1-p), accuracy=sum(pmax(p*a,(1-p)*b)),
      conflict=sum(mass[con]), override=sum(mass[over]), hist)
  },numeric(24))
  rowMeans(res)
}
summary_rows <- list(); histograms <- list(); main <- list()
for (nm in names(samples)) {
  z <- samples[[nm]]
  for (rule in names(rules)) {
    m <- metrics(z$probability_A, rules[[rule]])
    cc <- tabulate(match(z$spatial_cell,active),nbins=C)
    pc <- as.integer(table(z$probability_range))
    summary_rows[[length(summary_rows)+1L]] <- data.frame(sample=nm,rule=rule,
                                                          n=nrow(z),unique_pairs=length(unique(z$occupation_pair)),
                                                          prior_only=100*m[1],accuracy=100*m[2],adviser_gain=100*(m[2]-m[1]),
                                                          conflict=100*m[3],override=100*m[4],
                                                          override_given_conflict=if(m[3]>0)100*m[4]/m[3] else NA_real_,
                                                          prior_bin_RMSE=sqrt(mean((pc-quota)^2)),grid_RMSE=sqrt(mean((cc-N/C)^2)),
                                                          occupied_cells=sum(cc>0),grid_squared_counts=sum(cc^2),row.names=NULL)
    if(rule=="Mixed") {histograms[[nm]] <- 100*m[5:24]; main[[nm]] <- m[1:4]}
  }
}
summary <- do.call(rbind,summary_rows)
benchmark <- 100*metrics(.65,rules$Mixed)[2]
print(summary, row.names=FALSE, digits=4)
cat("Fixed 65% prior benchmark (mixed reliabilities):", benchmark,"%\n")
write.csv(summary,file.path(out,"sampling_comparison.csv"),row.names=FALSE)
# 6. PLOTS -- PNG ONLY
n <- length(samples); colours <- c("#16858b","#777e80","#3677a0")[seq_len(n)]
start_png <- function(name, width=1600,height=800) {
  png(file.path(out,name),width=width,height=height,res=150)
}
start_png("01_typicality_space.png",width=600*n,height=650)
par(mfrow=c(1,n),mar=c(4.5,4.5,3,1))
for (i in seq_along(samples)) {
  z <- samples[[i]]
  plot(d$score_A,d$score_B,pch=16,cex=.25,col=adjustcolor("grey55",.12),
       xlim=c(0,100),ylim=c(0,100),xaxs="i",yaxs="i",asp=1,
       xlab="Typicality A",ylab="Typicality B",main=names(samples)[i])
  abline(h=seq(20,80,20),v=seq(20,80,20),col="grey85")
  abline(0,1,lty=2); abline(0,1/3,lty=3); abline(0,3,lty=3)
  points(z$score_A,z$score_B,pch=16,cex=.7,col=colours[i])
}
dev.off()
start_png("02_prior_distribution.png",width=600*n,height=650)
par(mfrow=c(1,n),mar=c(6,4,3,1))
ymax <- max(quota,unlist(lapply(samples,function(z) table(z$probability_range))))*1.15
for(i in seq_along(samples)) {
  barplot(table(samples[[i]]$probability_range),las=2,col=colours[i],ylim=c(0,ymax),
          main=names(samples)[i],ylab="Items")
  abline(h=quota,lty=2,lwd=2)
}
dev.off()
start_png("03_grid_cell_counts.png",width=600*n,height=650)
par(mfrow=c(1,n),mar=c(4,4,3,1))
maxcount <- max(unlist(lapply(samples,function(z) tabulate(z$spatial_cell,nbins=G^2))))
for(i in seq_along(samples)) {
  count <- tabulate(samples[[i]]$spatial_cell,nbins=G^2)
  count[!seq_len(G^2) %in% active] <- NA_integer_
  mat <- matrix(count,nrow=G)
  image(seq(10,90,20),seq(10,90,20),mat,zlim=c(0,maxcount),
        col=colorRampPalette(c("white",colours[i]))(101),asp=1,
        xlab="Typicality A",ylab="Typicality B",main=names(samples)[i])
  abline(h=seq(0,100,20),v=seq(0,100,20),col="grey70")
  for(j in seq_len(G^2)) text(10+20*((j-1)%%G),10+20*((j-1)%/%G),
                              if(is.na(count[j])) "-" else count[j],col=if(!is.na(count[j]) && count[j]>.7*maxcount) "white" else "black")
}
dev.off()
start_png("04_bayesian_comparison.png")
par(mfrow=c(1,2),mar=c(5,4.5,3,1))
mm <- 100*do.call(cbind,main)
barplot(mm[1:2,,drop=FALSE],beside=TRUE,col=c("grey70","#16858b"),ylim=c(0,100),
        ylab="Expected accuracy (%)",main="Prior only vs prior + advisers")
abline(h=benchmark,lty=2); legend("topleft",c("Prior only","Prior + advisers","65% prior benchmark"),
                                  fill=c("grey70","#16858b",NA),lty=c(NA,NA,2),bty="n",cex=.8)
barplot(mm[3:4,,drop=FALSE],beside=TRUE,col=c("grey70","#16858b"),ylim=c(0,60),
        ylab="Percentage of all trials",main="Prior-evidence conflict and override")
legend("topright",c("Conflict","Override"),fill=c("grey70","#16858b"),bty="n",cex=.8)
dev.off()
start_png("05_posterior_distribution.png",width=600*n,height=650)
par(mfrow=c(1,n),mar=c(4.5,4,3,1))
ymax <- max(unlist(histograms))*1.1
for(i in seq_along(samples)) {
  v <- histograms[[i]]
  plot(0,0,type="n",xlim=c(0,100),ylim=c(0,ymax),xlab="Posterior P(A) (%)",ylab="Probability mass (%)",main=names(samples)[i])
  rect(seq(0,95,5),0,seq(5,100,5),v,col=colours[i],border="white"); abline(v=50,lty=2)
}
dev.off()
# 7. REPORT REPETITION -- not optimised, review before finalisation
cat("\nMost repeated occupations:\n"); print(head(sort(table(c(s$occupation_A,s$occupation_B)),decreasing=TRUE),15))
cat("\nMost repeated adjectives:\n"); print(head(sort(table(s$adjective),decreasing=TRUE),15))
cat("\nPrior counts:\n"); print(table(s$probability_range))
cat("\nGrid counts (nonempty eligible cells):\n"); print(setNames(counts,active))
cat("\nOutputs saved in:",normalizePath(out),"\n")



