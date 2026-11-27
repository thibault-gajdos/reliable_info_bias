rm(list = ls(all.names = TRUE))

suppressPackageStartupMessages({
  library(tidyverse)
  library(posterior)
  library(ggplot2)
  library(grid)
  library(loo)
})

# ==============================================================================
# 1. CONFIGURATION — EDIT PATHS HERE ONLY
# ==============================================================================

project_dir <- "/Users/bty615/Documents/GitHub/reliable_info_bias"
stan_dir    <- file.path(project_dir, "stan")
fits_dir    <- file.path(stan_dir, "results", "fits", "exp11_unaware")
loo_dir     <- file.path(stan_dir, "results", "loo", "exp11_unaware")
output_dir  <- file.path(stan_dir, "results")
figure_dir  <- file.path(output_dir, "figures")
table_dir   <- file.path(output_dir, "tables")

dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir,  recursive = TRUE, showWarnings = FALSE)

# Optional sections. Set FALSE only when the required files are unavailable.
RUN_PARTICIPANT_TESTS <- FALSE
RUN_LOO_COMPARISON    <- TRUE

N_PERM <- 10000L
SEED   <- 12345L

group_levels <- c(
  "Implicit Unaware Base Rate",
  "Implicit Aware Base Rate",
  "Explicit Undirected Base Rate",
  "Explicit True Base Rate",
  "Explicit Deceptive Base Rate"
)

group_short <- c(
  "Implicit Unaware Base Rate"    = "Implicit Unaware",
  "Implicit Aware Base Rate"      = "Implicit Aware",
  "Explicit Undirected Base Rate" = "Explicit Undirected",
  "Explicit True Base Rate"       = "Explicit True",
  "Explicit Deceptive Base Rate"  = "Explicit Deceptive"
)

group_cols <- c(
  "Implicit Unaware Base Rate"    = "#F4A3A3",
  "Implicit Aware Base Rate"      = "#8FD694",
  "Explicit Undirected Base Rate" = "#E69F00",
  "Explicit True Base Rate"       = "#1B7837",
  "Explicit Deceptive Base Rate"  = "#8B0000"
)

group_axis_labels <- c(
  "Implicit Unaware Base Rate"    = "Implicit\nUnaware",
  "Implicit Aware Base Rate"      = "Implicit\nAware",
  "Explicit Undirected Base Rate" = "Explicit\nUndirected",
  "Explicit True Base Rate"       = "Explicit\nTrue",
  "Explicit Deceptive Base Rate"  = "Explicit\nDeceptive"
)

fit_files <- c(
  "Implicit Unaware Base Rate" = "leta_2channels_unaware_exp11.rdata",
  "Implicit Aware Base Rate" = "leta_2channels_aware_exp11.rdata",
  "Explicit Undirected Base Rate" = "leta_2channels_aware_exp12.rdata",
  "Explicit True Base Rate" = "leta_2channels_truthful_exp13.rdata",
  "Explicit Deceptive Base Rate" = "leta_2channels_deceptive_exp13.rdata"
)

# Master list used for ordering.
parameter_names <- c(
  "mu_alpha",
  "mu_beta",
  "mu_lambda",
  "mu_delta",
  "mu_eta",
  "mu_alpha0",
  "mu_beta0"
)

parameter_labels <- c(
  "mu_alpha"  = "alpha",
  "mu_beta"   = "beta",
  "mu_lambda" = "lambda",
  "mu_delta"  = "delta",
  "mu_eta"    = "eta",
  "mu_alpha0" = "alpha[0]",
  "mu_beta0"  = "beta[0]"
)

reference_values <- c(
  "mu_alpha"  = 1,
  "mu_beta"   = 0,
  "mu_lambda" = 0,
  "mu_delta"  = 1,
  "mu_eta"    = 0,
  "mu_alpha0" = 1,
  "mu_beta0"  = 0
)

# ==============================================================================
# 2. GENERAL HELPERS
# ==============================================================================

save_plot_both <- function(plot, stem, width, height) {
  ggsave(
    file.path(figure_dir, paste0(stem, ".png")),
    plot,
    width = width,
    height = height,
    dpi = 300
  )
  
  ggsave(
    file.path(figure_dir, paste0(stem, ".pdf")),
    plot,
    width = width,
    height = height
  )
}

load_single_object <- function(path, preferred_name = NULL) {
  
  if (!file.exists(path)) {
    stop("File not found: ", path)
  }
  
  e <- new.env(parent = emptyenv())
  loaded <- load(path, envir = e)
  
  if (!is.null(preferred_name) && preferred_name %in% loaded) {
    return(e[[preferred_name]])
  }
  
  if (length(loaded) == 1L) {
    return(e[[loaded]])
  }
  
  stop(
    "File contains several objects and '",
    preferred_name,
    "' was not found: ",
    path
  )
}

load_fit <- function(filename) {
  
  fit <- load_single_object(
    file.path(fits_dir, filename),
    "fit"
  )
  
  if (!inherits(fit, c("CmdStanMCMC", "CmdStanFit"))) {
    stop("Object is not a CmdStan fit: ", filename)
  }
  
  fit
}

# Identify the model from its filename.
# The order is important because "learning_localeta"
# also contains the shorter string "localeta".

get_model_spec <- function(filename) {
  
  filename_lower <- tolower(basename(filename))
  
  if (str_detect(filename_lower, "learning_localeta")) {
    return(list(
      model = "Learning + Local eta",
      parameters = c(
        "mu_alpha",
        "mu_beta",
        "mu_lambda",
        "mu_delta",
        "mu_eta"
      )
    ))
  }
  
  if (str_detect(filename_lower, "localeta")) {
    return(list(
      model = "Local eta",
      parameters = c(
        "mu_alpha",
        "mu_beta",
        "mu_lambda",
        "mu_eta"
      )
    ))
  }
  
  if (str_detect(filename_lower, "learning")) {
    return(list(
      model = "Learning",
      parameters = c(
        "mu_alpha",
        "mu_beta",
        "mu_lambda",
        "mu_delta"
      )
    ))
  }
  
  if (str_detect(filename_lower, "simple")) {
    return(list(
      model = "Simple",
      parameters = c(
        "mu_alpha",
        "mu_beta",
        "mu_lambda"
      )
    ))
  }
  
  # Test the more specific name first: leta_2channels also contains 2channels.
  if (str_detect(filename_lower, "leta_2channels")) {
    return(list(
      model = "Local eta + 2 channels",
      parameters = c(
        "mu_alpha", "mu_beta", "mu_lambda", "mu_eta",
        "mu_alpha0", "mu_beta0", "mu_delta"
      )
    ))
  }
  
  if (str_detect(filename_lower, "2channels")) {
    return(list(
      model = "2 channels",
      parameters = c(
        "mu_alpha", "mu_beta", "mu_lambda",
        "mu_alpha0", "mu_beta0", "mu_delta"
      )
    ))
  }
  
  stop(
    "Could not identify model type from filename: ",
    filename
  )
}

fits <- set_names(
  map(unname(fit_files), load_fit),
  names(fit_files)
)

model_specs <- map(
  fit_files,
  get_model_spec
)

model_types <- unique(
  map_chr(model_specs, "model")
)

if (length(model_types) != 1L) {
  stop(
    "The five group files do not all use the same model. Found: ",
    paste(model_types, collapse = ", ")
  )
}

cat(
  "Loaded ",
  model_types,
  " fits for all five groups.\n",
  sep = ""
)

# ==============================================================================
# 3. GROUP-LEVEL POSTERIOR DRAWS
# ==============================================================================

extract_group_draws <- function(
    fit,
    group_name,
    alpha_scale = 6,
    delta_scale = 2
) {
  
  d <- as_draws_df(
    fit$draws()
  )
  
  filename <- unname(
    fit_files[[group_name]]
  )
  
  spec <- get_model_spec(
    filename
  )
  
  expected_parameters <- spec$parameters
  
  is_two_channel <- str_detect(
    tolower(basename(filename)),
    "2channels"
  )
  
  # Preferred route:
  # use transformed generated quantities saved directly by Stan.
  
  if (all(expected_parameters %in% names(d))) {
    
    out <- d %>%
      select(
        all_of(expected_parameters)
      )
    
  } else {
    
    # Fallback route:
    # transform raw group-level mu_pr parameters.
    
    n_parameters <- length(
      expected_parameters
    )
    
    bracket <- paste0(
      "mu_pr[",
      seq_len(n_parameters),
      "]"
    )
    
    dotted <- paste0(
      "mu_pr.",
      seq_len(n_parameters),
      "."
    )
    
    if (all(bracket %in% names(d))) {
      
      raw_names <- bracket
      
    } else if (all(dotted %in% names(d))) {
      
      raw_names <- dotted
      
    } else {
      
      raw_names <- names(d)[
        str_detect(
          names(d),
          "^mu_pr(\\[|\\.)"
        )
      ]
      
      raw_names <- raw_names[
        seq_len(
          min(
            n_parameters,
            length(raw_names)
          )
        )
      ]
    }
    
    if (length(raw_names) < n_parameters) {
      
      stop(
        "Could not find the expected group-level parameters for ",
        group_name,
        "\nModel identified from filename: ",
        spec$model,
        "\nExpected: ",
        paste(expected_parameters, collapse = ", "),
        "\nAvailable matching names: ",
        paste(
          names(d)[
            str_detect(
              names(d),
              "mu_|alpha|beta|lambda|delta|eta"
            )
          ],
          collapse = ", "
        )
      )
    }
    
    out <- d %>%
      select(
        all_of(
          raw_names[
            seq_len(n_parameters)
          ]
        )
      )
    
    names(out) <- expected_parameters
    
    # -------------------------------------------------------------------------
    # Transform raw mu_pr parameters onto the scales used by the Stan model.
    # -------------------------------------------------------------------------
    
    if ("mu_alpha" %in% expected_parameters) {
      out$mu_alpha <-
        pnorm(out$mu_alpha) * alpha_scale
    }
    
    if ("mu_lambda" %in% expected_parameters) {
      out$mu_lambda <-
        pnorm(out$mu_lambda)
    }
    
    # NEW alpha0 parameter
    if ("mu_alpha0" %in% expected_parameters) {
      out$mu_alpha0 <-
        pnorm(out$mu_alpha0) * alpha_scale
    }
    
    if ("mu_delta" %in% expected_parameters) {
      
      # In the new 2-channel model:
      #
      # mu_delta = Phi_approx(mu_pr[7])
      #
      # therefore delta is bounded 0–1.
      
      if (is_two_channel) {
        
        out$mu_delta <-
          pnorm(out$mu_delta)
        
      } else {
        
        # Retain old transformation for old models.
        out$mu_delta <-
          pnorm(out$mu_delta) * delta_scale
      }
    }
  }
  
  out %>%
    mutate(
      draw_id = row_number(),
      group = group_name
    ) %>%
    relocate(
      group,
      draw_id
    )
}

draws_wide <- imap_dfr(
  fits,
  extract_group_draws
) %>%
  mutate(
    group = factor(
      group,
      levels = group_levels
    )
  )

draws_long <- draws_wide %>%
  pivot_longer(
    any_of(parameter_names),
    names_to = "parameter",
    values_to = "value"
  ) %>%
  filter(
    is.finite(value)
  ) %>%
  mutate(
    parameter = factor(
      parameter,
      levels = parameter_names
    ),
    parameter_clean = recode(
      as.character(parameter),
      !!!parameter_labels
    )
  )

active_parameter_names <-
  parameter_names[
    parameter_names %in%
      unique(as.character(draws_long$parameter))
  ]

stopifnot(
  all(is.finite(draws_long$value)),
  n_distinct(draws_long$group) == 5L,
  length(active_parameter_names) ==
    length(model_specs[[1]]$parameters)
)

cat(
  "\nParameters found in the selected model:\n"
)

print(
  unname(
    parameter_labels[
      active_parameter_names
    ]
  )
)

# ==============================================================================
# 4. PREPARE RELIABILITY DISTORTION AND SEQUENTIAL WEIGHTS
# ==============================================================================

# alpha and beta transform the EXPLICIT SAMPLE RELIABILITIES.
#
# alpha0 and beta0 are NOT used here because they transform the prior belief.

distort_reliability <- function(
    x_percent,
    alpha,
    beta
) {
  
  p <- x_percent / 100
  
  epsv <- 1e-6
  
  p <- pmin(
    pmax(p, epsv),
    1 - epsv
  )
  
  logitp <- log(
    p / (1 - p)
  )
  
  distorted_p <-
    1 /
    (
      1 +
        exp(
          -(
            alpha * logitp +
              beta
          )
        )
    )
  
  distorted_p * 100
}

big_plot_theme <-
  theme_bw(base_size = 12) +
  theme(
    axis.title.x = element_text(
      size = 15,
      face = "bold"
    ),
    axis.title.y = element_text(
      size = 15,
      face = "bold"
    ),
    axis.text = element_text(
      size = 11
    ),
    plot.title = element_text(
      size = 16,
      face = "bold"
    ),
    plot.subtitle = element_text(
      size = 12
    ),
    legend.title = element_blank(),
    legend.text = element_text(
      size = 10
    ),
    legend.background = element_blank(),
    legend.key.size = unit(
      0.55,
      "cm"
    ),
    legend.spacing.x = unit(
      0.15,
      "cm"
    ),
    legend.spacing.y = unit(
      0.05,
      "cm"
    ),
    panel.grid.minor = element_blank()
  )

x_grid <- seq(
  0,
  100,
  length.out = 501
)

x_dots <- c(
  50,
  55,
  65
)

distortion_curve_one_group <- function(
    df_group,
    x_vals
) {
  
  alpha_draws <- df_group$mu_alpha
  beta_draws  <- df_group$mu_beta
  
  map_dfr(
    x_vals,
    function(xi) {
      
      y_draws <- distort_reliability(
        xi,
        alpha_draws,
        beta_draws
      )
      
      tibble(
        x = xi,
        mean = mean(
          y_draws,
          na.rm = TRUE
        ),
        l95 = quantile(
          y_draws,
          0.025,
          na.rm = TRUE
        ),
        u95 = quantile(
          y_draws,
          0.975,
          na.rm = TRUE
        )
      )
    }
  )
}

distortion_df <- draws_wide %>%
  group_split(group) %>%
  map_dfr(
    function(df_g) {
      
      gname <- as.character(
        df_g$group[1]
      )
      
      distortion_curve_one_group(
        df_g,
        x_grid
      ) %>%
        mutate(
          group = gname
        )
    }
  ) %>%
  mutate(
    group = factor(
      group,
      levels = group_levels
    )
  )

distortion_dots_df <- draws_wide %>%
  group_split(group) %>%
  map_dfr(
    function(df_g) {
      
      gname <- as.character(
        df_g$group[1]
      )
      
      distortion_curve_one_group(
        df_g,
        x_dots
      ) %>%
        mutate(
          group = gname
        )
    }
  ) %>%
  mutate(
    group = factor(
      group,
      levels = group_levels
    )
  )

# ------------------------------------------------------------------------------
# Sequential-position weights from lambda
# ------------------------------------------------------------------------------

positions <- 1:6

position_weights <- draws_wide %>%
  group_split(group) %>%
  map_dfr(
    function(df) {
      
      map_dfr(
        positions,
        function(position) {
          
          values <- exp(
            df$mu_lambda *
              (position - 6)
          )
          
          tibble(
            position = position,
            mean = mean(values),
            l95 = quantile(
              values,
              .025
            ),
            u95 = quantile(
              values,
              .975
            )
          )
        }
      ) %>%
        mutate(
          group = as.character(
            df$group[1]
          )
        )
    }
  ) %>%
  mutate(
    group = factor(
      group,
      levels = group_levels
    )
  )

# ==============================================================================
# 5. ALL FIGURES
# ==============================================================================

# ------------------------------------------------------------------------------
# 5A. Posterior-distribution figure
# ------------------------------------------------------------------------------

# This plot now includes:
#
# alpha
# beta
# lambda
# delta
# eta
# alpha0
# beta0

p_distributions <- ggplot(
  draws_long,
  aes(
    value,
    fill = group,
    colour = group
  )
) +
  
  geom_histogram(
    aes(
      y = after_stat(density)
    ),
    bins = 60,
    position = "identity",
    alpha = 0.42,
    linewidth = 0.25
  ) +
  
  facet_wrap(
    ~parameter_clean,
    scales = "free",
    nrow = 1,
    labeller = label_parsed
  ) +
  
  scale_fill_manual(
    values = group_cols,
    guide = guide_legend(
      ncol = 1
    )
  ) +
  
  scale_colour_manual(
    values = group_cols,
    guide = guide_legend(
      ncol = 1
    )
  ) +
  
  labs(
    title = "Transformed Posterior Parameter Distributions",
    subtitle = paste(
      "Five groups,",
      model_types,
      "model"
    ),
    x = "Parameter value",
    y = "Density",
    fill = NULL,
    colour = NULL
  ) +
  
  theme_bw(
    base_size = 15
  ) +
  
  theme(
    panel.grid.major = element_line(
      colour = "grey92"
    ),
    panel.grid.minor = element_blank(),
    strip.background = element_rect(
      fill = "grey88",
      colour = "grey70"
    ),
    strip.text = element_text(
      face = "bold",
      size = 14
    ),
    plot.title = element_text(
      face = "bold",
      size = 17
    ),
    plot.subtitle = element_text(
      size = 12,
      colour = "grey35"
    ),
    axis.title = element_text(
      face = "bold",
      size = 14
    ),
    axis.text = element_text(
      size = 11
    ),
    legend.position = "bottom",
    legend.text = element_text(
      size = 12,
      face = "bold"
    ),
    legend.key.size = unit(
      0.9,
      "lines"
    )
  )

print(
  p_distributions
)

save_plot_both(
  p_distributions,
  "posterior_distributions_five_groups",
  16,
  5
)

# ------------------------------------------------------------------------------
# 5A2. ALPHA / BETA / ALPHA0 / BETA0 POSTERIOR DISTRIBUTIONS
# ------------------------------------------------------------------------------

alpha_beta_parameters <- draws_long %>%
  filter(
    parameter %in% c(
      "mu_alpha",
      "mu_beta",
      "mu_alpha0",
      "mu_beta0"
    )
  ) %>%
  mutate(
    parameter_clean = factor(
      parameter_clean,
      levels = c(
        "alpha",
        "beta",
        "alpha[0]",
        "beta[0]"
      )
    )
  )

alpha_beta_reference <- tibble(
  parameter_clean = factor(
    c(
      "alpha",
      "beta",
      "alpha[0]",
      "beta[0]"
    ),
    levels = c(
      "alpha",
      "beta",
      "alpha[0]",
      "beta[0]"
    )
  ),
  reference = c(
    1,
    0,
    1,
    0
  )
)

p_alpha_beta <- ggplot(
  alpha_beta_parameters,
  aes(
    x = value,
    fill = group,
    colour = group
  )
) +
  
  geom_density(
    alpha = 0.20,
    linewidth = 1
  ) +
  
  geom_vline(
    data = alpha_beta_reference,
    aes(
      xintercept = reference
    ),
    inherit.aes = FALSE,
    linetype = "dashed",
    colour = "black",
    linewidth = 0.8
  ) +
  
  facet_wrap(
    ~parameter_clean,
    scales = "free_x",
    nrow = 1,
    labeller = label_parsed
  ) +
  
  scale_fill_manual(
    values = group_cols
  ) +
  
  scale_colour_manual(
    values = group_cols
  ) +
  
  labs(
    title = "Evidence and prior transformation parameters",
    x = "Posterior value",
    y = "Density",
    fill = NULL,
    colour = NULL
  ) +
  
  theme_bw(
    base_size = 15
  ) +
  
  theme(
    panel.grid.major = element_line(
      colour = "grey92"
    ),
    panel.grid.minor = element_blank(),
    strip.background = element_rect(
      fill = "grey88",
      colour = "grey70"
    ),
    strip.text = element_text(
      face = "bold",
      size = 14
    ),
    plot.title = element_text(
      face = "bold",
      size = 17
    ),
    axis.title = element_text(
      face = "bold",
      size = 14
    ),
    axis.text = element_text(
      size = 11
    ),
    legend.position = "bottom",
    legend.text = element_text(
      size = 11,
      face = "bold"
    )
  )

print(
  p_alpha_beta
)

save_plot_both(
  p_alpha_beta,
  "alpha_beta_alpha0_beta0_posteriors_five_groups",
  15,
  5
)

# ------------------------------------------------------------------------------
# 5B. Reliability-distortion figure
# ------------------------------------------------------------------------------

# IMPORTANT:
# This deliberately continues to use ONLY alpha and beta.
#
# alpha0 and beta0 operate on the PRIOR, not on sample reliability.

p_distortion <- ggplot() +
  
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    linewidth = 1,
    color = "black"
  ) +
  
  geom_ribbon(
    data = distortion_df,
    aes(
      x = x,
      ymin = l95,
      ymax = u95,
      fill = group
    ),
    alpha = 0.12,
    colour = NA
  ) +
  
  geom_line(
    data = distortion_df,
    aes(
      x = x,
      y = mean,
      color = group
    ),
    linewidth = 1.4
  ) +
  
  geom_errorbar(
    data = distortion_dots_df,
    aes(
      x = x,
      ymin = l95,
      ymax = u95,
      color = group
    ),
    width = 0,
    linewidth = 0.7
  ) +
  
  geom_point(
    data = distortion_dots_df,
    aes(
      x = x,
      y = mean,
      fill = group
    ),
    shape = 21,
    size = 3.2,
    color = "black",
    stroke = 0.5
  ) +
  
  scale_color_manual(
    values = group_cols
  ) +
  
  scale_fill_manual(
    values = group_cols
  ) +
  
  coord_fixed() +
  
  labs(
    title = "Reliability distortion",
    x = "True reliability (%)",
    y = "Distorted reliability (%)"
  ) +
  
  xlim(
    0,
    100
  ) +
  
  ylim(
    0,
    100
  ) +
  
  big_plot_theme +
  
  theme(
    legend.position = "bottom",
    legend.box = "horizontal"
  )

print(
  p_distortion
)

save_plot_both(
  p_distortion,
  "reliability_distortion_5groups_base_rate_colours",
  7,
  6
)

write_csv(
  distortion_dots_df,
  file.path(
    table_dir,
    "distorted_reliability_50_55_65.csv"
  )
)

# ------------------------------------------------------------------------------
# 5C. Sequential-position weighting figure
# ------------------------------------------------------------------------------

p_weights <- ggplot(
  position_weights,
  aes(
    position,
    mean,
    colour = group,
    fill = group
  )
) +
  
  geom_ribbon(
    aes(
      ymin = l95,
      ymax = u95
    ),
    colour = NA,
    alpha = .10
  ) +
  
  geom_line(
    linewidth = 1
  ) +
  
  geom_point(
    size = 2
  ) +
  
  scale_x_continuous(
    breaks = positions
  ) +
  
  scale_colour_manual(
    values = group_cols
  ) +
  
  scale_fill_manual(
    values = group_cols
  ) +
  
  labs(
    x = "Sample position",
    y = "Weight relative to sample 6",
    colour = NULL,
    fill = NULL
  ) +
  
  theme_bw(
    base_size = 13
  ) +
  
  theme(
    legend.position = "bottom"
  )

print(
  p_weights
)

save_plot_both(
  p_weights,
  "sequential_weights_five_groups",
  10,
  7
)

write_csv(
  position_weights,
  file.path(
    table_dir,
    "sequential_position_weights.csv"
  )
)

# ------------------------------------------------------------------------------
# 5D. Delta and eta posterior figure
# ------------------------------------------------------------------------------

# These are group-level posterior distributions,
# not participant distributions.

delta_eta <- draws_long %>%
  filter(
    parameter %in% c(
      "mu_delta",
      "mu_eta"
    )
  ) %>%
  mutate(
    parameter_clean = factor(
      parameter_clean,
      levels = c(
        "delta",
        "eta"
      )
    )
  )

available_delta_eta <- intersect(
  c(
    "mu_delta",
    "mu_eta"
  ),
  active_parameter_names
)

if (length(available_delta_eta) > 0L) {
  
  reference_lines <- tibble(
    parameter = available_delta_eta,
    
    parameter_clean = factor(
      unname(
        parameter_labels[
          available_delta_eta
        ]
      ),
      levels = c(
        "delta",
        "eta"
      )
    ),
    
    reference = unname(
      reference_values[
        available_delta_eta
      ]
    )
  )
  
  p_delta_eta <- ggplot(
    delta_eta,
    aes(
      group,
      value,
      fill = group
    )
  ) +
    
    geom_boxplot(
      width = 0.60,
      colour = "black",
      linewidth = 0.40,
      outlier.shape = NA
    ) +
    
    geom_hline(
      data = reference_lines,
      aes(
        yintercept = reference
      ),
      inherit.aes = FALSE,
      linetype = "dashed",
      colour = "red"
    ) +
    
    facet_wrap(
      ~parameter_clean,
      scales = "free_y",
      nrow = 1,
      labeller = label_parsed
    ) +
    
    scale_fill_manual(
      values = group_cols
    ) +
    
    scale_x_discrete(
      labels = group_axis_labels
    ) +
    
    labs(
      x = NULL,
      y = "Posterior value",
      fill = NULL
    ) +
    
    theme_bw(
      base_size = 16
    ) +
    
    theme(
      panel.grid.major = element_line(
        colour = "grey88",
        linewidth = 0.40
      ),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(
        colour = "grey40",
        linewidth = 0.45
      ),
      strip.background = element_rect(
        fill = "grey82",
        colour = "grey40",
        linewidth = 0.45
      ),
      strip.text = element_text(
        face = "bold",
        size = 17
      ),
      axis.title.y = element_text(
        face = "bold",
        size = 17
      ),
      axis.text.x = element_text(
        face = "bold",
        size = 9.5
      ),
      axis.text.y = element_text(
        face = "bold",
        size = 10
      ),
      axis.ticks = element_line(
        linewidth = 0.35
      ),
      legend.position = "none",
      plot.margin = margin(
        10,
        12,
        10,
        10
      )
    )
  
  delta_eta_filename <-
    if (identical(
      available_delta_eta,
      "mu_eta"
    )) {
      
      "eta_posterior_five_groups"
      
    } else if (identical(
      available_delta_eta,
      "mu_delta"
    )) {
      
      "delta_posterior_five_groups"
      
    } else {
      
      "delta_eta_posteriors_five_groups"
    }
  
  print(
    p_delta_eta
  )
  
  save_plot_both(
    p_delta_eta,
    delta_eta_filename,
    12,
    5.5
  )
  
} else {
  
  cat(
    "\nNo delta or eta parameter is estimated by this model; skipping that figure.\n"
  )
}

# ==============================================================================
# 6. POSTERIOR SUMMARIES AND REFERENCE-VALUE PROBABILITIES
# ==============================================================================

posterior_summary <- draws_long %>%
  group_by(
    group,
    parameter_clean
  ) %>%
  summarise(
    mean = mean(value),
    median = median(value),
    sd = sd(value),
    l95 = quantile(
      value,
      .025
    ),
    u95 = quantile(
      value,
      .975
    ),
    .groups = "drop"
  )

writeup_table <- posterior_summary %>%
  mutate(
    result = sprintf(
      "M = %.3f, 95%% CrI [%.3f, %.3f]",
      mean,
      l95,
      u95
    )
  ) %>%
  select(
    group,
    parameter_clean,
    result
  ) %>%
  pivot_wider(
    names_from = parameter_clean,
    values_from = result
  )

reference_stats <- draws_long %>%
  mutate(
    reference = unname(
      reference_values[
        as.character(parameter)
      ]
    )
  ) %>%
  group_by(
    group,
    parameter_clean,
    reference
  ) %>%
  summarise(
    probability_above = mean(
      value > reference
    ),
    probability_below = mean(
      value < reference
    ),
    l95 = quantile(
      value,
      .025
    ),
    u95 = quantile(
      value,
      .975
    ),
    .groups = "drop"
  ) %>%
  mutate(
    credible_interval_excludes_reference =
      l95 > reference |
      u95 < reference
  )

write_csv(
  posterior_summary,
  file.path(
    table_dir,
    "group_posterior_summaries.csv"
  )
)

write_csv(
  writeup_table,
  file.path(
    table_dir,
    "group_posterior_writeup_table.csv"
  )
)

write_csv(
  reference_stats,
  file.path(
    table_dir,
    "posterior_reference_value_tests.csv"
  )
)

cat(
  "\n=========================================================\n"
)

cat(
  "GROUP POSTERIOR SUMMARIES\n"
)

cat(
  "=========================================================\n\n"
)

print(
  posterior_summary,
  n = Inf,
  width = Inf
)

cat(
  "\n=========================================================\n"
)

cat(
  "WRITE-UP TABLE: M AND 95% CrI FOR EACH GROUP × PARAMETER\n"
)

cat(
  "=========================================================\n\n"
)

print(
  writeup_table,
  n = Inf,
  width = Inf
)

cat(
  "\n=========================================================\n"
)

cat(
  "POSTERIOR PROBABILITIES AGAINST REFERENCE VALUES\n"
)

cat(
  "=========================================================\n\n"
)

print(
  reference_stats,
  n = Inf,
  width = Inf
)

# ==============================================================================
# 7. BAYESIAN PAIRWISE POSTERIOR CONTRASTS
# ==============================================================================

# Groups were fitted independently.
# Equal numbers of draws are paired only to generate
# Monte Carlo draws from the difference distribution.

posterior_contrast <- function(
    parameter_name,
    group_1,
    group_2
) {
  
  x1 <- draws_long %>%
    filter(
      parameter == parameter_name,
      group == group_1
    ) %>%
    pull(value)
  
  x2 <- draws_long %>%
    filter(
      parameter == parameter_name,
      group == group_2
    ) %>%
    pull(value)
  
  n <- min(
    length(x1),
    length(x2)
  )
  
  difference <-
    sample(
      x1,
      n
    ) -
    sample(
      x2,
      n
    )
  
  tibble(
    parameter = unname(
      parameter_labels[
        parameter_name
      ]
    ),
    group_1 = group_1,
    group_2 = group_2,
    mean_difference = mean(
      difference
    ),
    l95 = quantile(
      difference,
      .025
    ),
    u95 = quantile(
      difference,
      .975
    ),
    probability_group1_greater =
      mean(
        difference > 0
      ),
    probability_group1_lower =
      mean(
        difference < 0
      ),
    credible_interval_excludes_zero =
      l95 > 0 |
      u95 < 0
  )
}

set.seed(
  SEED
)

group_pairs <- combn(
  group_levels,
  2,
  simplify = FALSE
)

posterior_pairwise <- map_dfr(
  active_parameter_names,
  function(parameter_name) {
    
    map_dfr(
      group_pairs,
      ~posterior_contrast(
        parameter_name,
        .x[1],
        .x[2]
      )
    )
  }
)

write_csv(
  posterior_pairwise,
  file.path(
    table_dir,
    "bayesian_pairwise_parameter_contrasts.csv"
  )
)

cat(
  "\n=========================================================\n"
)

cat(
  "ALL BAYESIAN PAIRWISE PARAMETER CONTRASTS\n"
)

cat(
  "=========================================================\n\n"
)

print(
  posterior_pairwise,
  n = Inf,
  width = Inf
)

cat(
  "\n=========================================================\n"
)

cat(
  "CONTRASTS WHOSE 95% CrI EXCLUDES ZERO\n"
)

cat(
  "=========================================================\n\n"
)

print(
  posterior_pairwise %>%
    filter(
      credible_interval_excludes_zero
    ),
  n = Inf,
  width = Inf
)

# ==============================================================================
# 8. PARTICIPANT-LEVEL ESTIMATES AND RANDOMISATION TESTS
# ==============================================================================

# For the 2channels model:
#
# params[,1] = alpha
# params[,2] = beta
# params[,3] = lambda
# params[,4] = eta
# params[,5] = alpha0
# params[,6] = beta0
# params[,7] = delta

extract_participant_params <- function(
    fit,
    group_name
) {
  
  filename <- unname(
    fit_files[[group_name]]
  )
  
  spec <- get_model_spec(
    filename
  )
  
  participant_parameter_names <- unname(
    parameter_labels[
      spec$parameters
    ]
  )
  
  s <- fit$summary(
    variables = "params"
  ) %>%
    as_tibble()
  
  parsed <- str_match(
    s$variable,
    "^params\\[([0-9]+),([0-9]+)\\]$"
  )
  
  out <- tibble(
    participant_index = as.integer(
      parsed[, 2]
    ),
    parameter_index = as.integer(
      parsed[, 3]
    ),
    estimate = s$mean
  ) %>%
    filter(
      !is.na(participant_index),
      parameter_index %in%
        seq_along(
          participant_parameter_names
        )
    ) %>%
    mutate(
      parameter =
        participant_parameter_names[
          parameter_index
        ],
      group = group_name,
      participant_id = paste(
        group_name,
        participant_index,
        sep = "__"
      )
    ) %>%
    select(
      participant_id,
      participant_index,
      group,
      parameter,
      estimate
    )
  
  if (nrow(out) == 0) {
    stop(
      "No participant-level params found for ",
      group_name
    )
  }
  
  out
}

randomisation_test <- function(
    data,
    parameter_name,
    group_1,
    group_2,
    n_perm = N_PERM
) {
  
  d <- data %>%
    filter(
      parameter == parameter_name,
      group %in% c(
        group_1,
        group_2
      ),
      is.finite(estimate)
    )
  
  observed <-
    mean(
      d$estimate[
        d$group == group_1
      ]
    ) -
    mean(
      d$estimate[
        d$group == group_2
      ]
    )
  
  permuted <- replicate(
    n_perm,
    {
      
      shuffled <- sample(
        d$group,
        replace = FALSE
      )
      
      mean(
        d$estimate[
          shuffled == group_1
        ]
      ) -
        mean(
          d$estimate[
            shuffled == group_2
          ]
        )
    }
  )
  
  tibble(
    parameter = parameter_name,
    group_1 = group_1,
    group_2 = group_2,
    
    n_group_1 = sum(
      d$group == group_1
    ),
    
    n_group_2 = sum(
      d$group == group_2
    ),
    
    mean_group_1 = mean(
      d$estimate[
        d$group == group_1
      ]
    ),
    
    mean_group_2 = mean(
      d$estimate[
        d$group == group_2
      ]
    ),
    
    observed_difference = observed,
    
    randomisation_p =
      (
        sum(
          abs(permuted) >=
            abs(observed)
        ) +
          1
      ) /
      (
        n_perm +
          1
      )
  )
}

if (RUN_PARTICIPANT_TESTS) {
  
  participant_parameters <- imap_dfr(
    fits,
    extract_participant_params
  )
  
  participant_counts <-
    participant_parameters %>%
    distinct(
      group,
      participant_id
    ) %>%
    count(
      group,
      name = "N"
    )
  
  print(
    participant_counts
  )
  
  set.seed(
    SEED
  )
  
  active_parameter_clean <- unname(
    parameter_labels[
      active_parameter_names
    ]
  )
  
  randomisation_stats <- map_dfr(
    active_parameter_clean,
    function(parameter_name) {
      
      map_dfr(
        group_pairs,
        ~randomisation_test(
          participant_parameters,
          parameter_name,
          .x[1],
          .x[2]
        )
      )
    }
  ) %>%
    group_by(
      parameter
    ) %>%
    mutate(
      p_holm = p.adjust(
        randomisation_p,
        method = "holm"
      )
    ) %>%
    ungroup()
  
  write_csv(
    participant_parameters,
    file.path(
      table_dir,
      "participant_parameter_posterior_means.csv"
    )
  )
  
  write_csv(
    randomisation_stats,
    file.path(
      table_dir,
      "pairwise_parameter_randomisation_tests.csv"
    )
  )
  
  cat(
    "\n=========================================================\n"
  )
  
  cat(
    "ALL PARTICIPANT-LEVEL RANDOMISATION TESTS\n"
  )
  
  cat(
    "=========================================================\n\n"
  )
  
  print(
    randomisation_stats,
    n = Inf,
    width = Inf
  )
  
  cat(
    "\n=========================================================\n"
  )
  
  cat(
    "HOLM-CORRECTED RANDOMISATION TESTS WITH p < .05\n"
  )
  
  cat(
    "=========================================================\n\n"
  )
  
  print(
    randomisation_stats %>%
      filter(
        p_holm < .05
      ) %>%
      arrange(
        parameter,
        p_holm
      ),
    n = Inf,
    width = Inf
  )
}
# ==============================================================================
# 9. LOO MODEL COMPARISON — AVAILABLE MODELS BY GROUP
# ==============================================================================

loo_file_map <- list(
  "Implicit Unaware Base Rate" = c(
    learning = "learning_unaware_exp11.rdata",
    local_eta = "localeta_unaware_exp11.rdata",
    learning_local_eta = "loo_learning_localeta_unaware_exp11.rdata",
    two_channels = "2channels_unaware_exp11.rdata",
    local_eta_two_channels = "leta_2channels_unaware_exp11.rdata"
  ),
  
  "Implicit Aware Base Rate" = c(
    learning = "learning_aware_exp11.rdata",
    local_eta = "localeta_aware_exp11.rdata",
    learning_local_eta = "loo_learning_localeta_aware_exp11.rdata",
    two_channels = "2channels_aware_exp11.rdata",
    local_eta_two_channels = "leta_2channels_aware_exp11.rdata"
  ),
  
  "Explicit Undirected Base Rate" = c(
    learning = "learning_aware_exp12.rdata",
    local_eta = "localeta_aware_exp12.rdata",
    learning_local_eta = "loo_learning_localeta_aware_exp12.rdata",
    two_channels = "2channels_aware_exp12.rdata",
    local_eta_two_channels = "leta_2channels_aware_exp12.rdata"
  ),
  
  "Explicit True Base Rate" = c(
    learning = "learning_truthful_exp13.rdata",
    local_eta = "localeta_truthful_exp13.rdata",
    learning_local_eta = "loo_learning_localeta_truthful_exp13.rdata",
    two_channels = "2channels_truthful_exp13.rdata",
    local_eta_two_channels = "leta_2channels_truthful_exp13.rdata"
  ),
  
  "Explicit Deceptive Base Rate" = c(
    learning = "learning_deceptive_exp13.rdata",
    local_eta = "localeta_deceptive_exp13.rdata",
    learning_local_eta = "loo_learning_localeta_deceptive_exp13.rdata",
    two_channels = "2channels_deceptive_exp13.rdata",
    local_eta_two_channels = "leta_2channels_deceptive_exp13.rdata"
  )
)

load_loo_object <- function(path) {
  
  if (!file.exists(path)) {
    stop("Model file not found: ", path)
  }
  
  e <- new.env(parent = emptyenv())
  loaded <- load(path, envir = e)
  
  loo_names <- loaded[
    map_lgl(loaded, ~inherits(e[[.x]], "loo"))
  ]
  
  if (length(loo_names) == 1L) {
    return(e[[loo_names]])
  }
  
  fit_names <- loaded[
    map_lgl(
      loaded,
      ~inherits(e[[.x]], c("CmdStanMCMC", "CmdStanFit"))
    )
  ]
  
  if (length(fit_names) != 1L) {
    stop(
      "Expected one loo object or one CmdStan fit in: ",
      path
    )
  }
  
  fit <- e[[fit_names]]
  
  if (!"log_lik" %in% fit$metadata()$model_params) {
    stop(
      "No saved log_lik found in: ", path,
      "\nLOO requires a pointwise log likelihood for each observation."
    )
  }
  
  log_lik <- fit$draws(
    variables = "log_lik",
    format = "draws_array"
  )
  
  loo::loo(as.array(log_lik))
}

compare_loo_group <- function(files, group_name) {
  
  paths <- file.path(loo_dir, unname(files))
  missing <- !file.exists(paths)
  if (any(missing)) {
    message(group_name, ": skipping missing LOO files: ",
            paste(basename(paths[missing]), collapse = ", "))
  }
  files <- files[!missing]
  if (length(files) < 2L) {
    stop("Fewer than two LOO models available for ", group_name)
  }
  objects <- set_names(
    map(unname(files), ~load_loo_object(file.path(loo_dir, .x))),
    names(files)
  )
  
  n_obs <- map_int(objects, ~nrow(.x$pointwise))
  
  if (n_distinct(n_obs) != 1L) {
    stop(
      "LOO models use different observation counts for ",
      group_name
    )
  }
  
  comparison <- loo_compare(objects) %>%
    as.data.frame() %>%
    rownames_to_column("model") %>%
    as_tibble()
  
  estimates <- imap_dfr(
    objects,
    function(x, model_name) {
      tibble(
        model = model_name,
        elpd_loo = x$estimates["elpd_loo", "Estimate"],
        se_elpd_loo = x$estimates["elpd_loo", "SE"],
        p_loo = x$estimates["p_loo", "Estimate"],
        se_p_loo = x$estimates["p_loo", "SE"],
        looic = x$estimates["looic", "Estimate"],
        se_looic = x$estimates["looic", "SE"]
      )
    }
  )
  
  comparison %>%
    select(model, elpd_diff, se_diff) %>%
    left_join(estimates, by = "model") %>%
    mutate(
      group = group_name,
      n_observations = unique(n_obs),
      .before = 1
    )
}

if (RUN_LOO_COMPARISON) {
  
  loo_summary <- imap_dfr(
    loo_file_map,
    compare_loo_group
  ) %>%
    mutate(
      group = factor(group, levels = group_levels),
      model_label = recode(
        model,
        learning = "Learning",
        local_eta = "Local eta",
        learning_local_eta = "Learning + Local eta",
        two_channels = "2 channels",
        local_eta_two_channels = "Local eta + 2 channels"
      ),
      model_label = factor(
        model_label,
        levels = c(
          "Learning",
          "Local eta",
          "Learning + Local eta",
          "2 channels",
          "Local eta + 2 channels"
        )
      )
    )
  
  best_models <- loo_summary %>%
    group_by(group) %>%
    slice_max(elpd_loo, n = 1, with_ties = FALSE) %>%
    ungroup()
  
  print(loo_summary, n = Inf, width = Inf)
  print(best_models, n = Inf, width = Inf)
  
  # Reference-style downward bars: best model is zero, others negative.
  # SE is the SE of the ELPD difference returned by loo_compare().
  p_loo_diff <- ggplot(
    loo_summary,
    aes(x = model_label, y = elpd_diff, fill = group)
  ) +
    geom_hline(yintercept = 0, linetype = "dashed", linewidth = .7) +
    geom_col(width = .78, colour = "grey30", linewidth = .2) +
    geom_errorbar(
      aes(ymin = elpd_diff - se_diff, ymax = elpd_diff + se_diff),
      width = .16, linewidth = .65, colour = "black"
    ) +
    facet_grid(. ~ group) +
    scale_fill_manual(values = group_cols, guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(.08, .04))) +
    labs(title = "LOO Model Comparison",
         x = "Model", y = expression(Delta*"ELPD (vs best model)")) +
    theme_classic(base_size = 12) +
    theme(
      plot.title = element_text(hjust = .5, face = "bold", size = 16),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = 10),
      axis.text.x = element_text(angle = 38, hjust = 1, vjust = 1),
      panel.spacing.x = unit(.7, "lines")
    )
  
  print(p_loo_diff)
}





library(dplyr)

diagnostic_table <- diag_rows %>%
  mutate(
    status = case_when(
      is.na(rhat) ~ "CHECK",
      rhat > 1.01 ~ "CHECK",
      ess_bulk < 400 ~ "CHECK",
      ess_tail < 400 ~ "CHECK",
      TRUE ~ "OK"
    )
  ) %>%
  arrange(group, desc(rhat))

print(
  diagnostic_table,
  n = Inf,
  width = Inf
)

cat("\nPARAMETERS NEEDING ATTENTION:\n")

diagnostic_table %>%
  filter(status == "CHECK") %>%
  print(n = Inf, width = Inf)


















# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

project_dir <- path.expand("~/Documents/GitHub/reliable_info_bias")
fits_dir <- file.path(
  project_dir,
  "stan/results/fits/exp11_unaware"
)
output_dir <- file.path(
  project_dir,
  "stan/results/four_model_analysis"
)
ANALYSIS_MODEL <- "learning_2channel_instr"
RUN_LOO <- TRUE
# Parent of the exact saved-LOO folder stan/results/loo/exp11_unaware.
LOO_DIR <- file.path(project_dir, "stan/results/loo")
SHOW_PLOTS <- TRUE
LOO_CORES <- 2L
SEED <- 4321L

# ==============================================================================
# 2. PACKAGES
# ==============================================================================

required_packages <- c(
  "cmdstanr",
  "posterior",
  "loo",
  "dplyr",
  "tidyr",
  "ggplot2"
)
missing_packages <- required_packages[!vapply(
  required_packages,
  requireNamespace,
  logical(1),
  quietly = TRUE
)]
if (length(missing_packages)) {
  stop(
    "Install these packages before running: ",
    paste(missing_packages, collapse = ", "),
    "\nFor cmdstanr, use the Stan R package repository."
  )
}
suppressPackageStartupMessages({
  library(cmdstanr)
  library(posterior)
  library(loo)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})
set.seed(SEED)
figure_dir <- file.path(output_dir, "parameter_and_loo_figures")
table_dir <- file.path(output_dir, "tables")
cache_dir <- file.path(output_dir, "loo_cache")
for (folder in c(figure_dir, table_dir, cache_dir)) {
  dir.create(
    folder,
    recursive = TRUE,
    showWarnings = FALSE
  )
}

# ==============================================================================
# 3. GROUPS, MODELS AND PARAMETERS
# ==============================================================================

groups <- c(
  IU = "unaware_exp11",
  IA = "aware_exp11",
  EU = "aware_exp12",
  ET = "truthful_exp13",
  ED = "deceptive_exp13"
)
group_labels <- c(
  IU = "Implicit Unaware",
  IA = "Implicit Aware",
  EU = "Explicit Undirected",
  ET = "Explicit True",
  ED = "Explicit Deceptive"
)
group_cols <- c(
  IU = "#F4A3A3",
  IA = "#8FD694",
  EU = "#E69F00",
  ET = "#1B7837",
  ED = "#8B0000"
)
model_labels <- c(
  simple = "Simple",
  learning = "Learning",
  learning_2channels = "Learning + two channels",
  learning_2channel_instr = "Learning + two channels + instruction"
)
model_axis <- c(
  simple = "Simple",
  learning = "Learning",
  learning_2channels = "Learning +\ntwo channels",
  learning_2channel_instr = "Learning + two\nchannels + instruction"
)
file_prefix <- c(
  simple = "simple",
  learning = "learning",
  learning_2channels = "learning_2channels",
  learning_2channel_instr = "learning_2channel_instr"
)

model_parameters <- list(
  simple = c("mu_alpha", "mu_beta", "mu_lambda"),
  learning = c(
    "mu_alpha",
    "mu_beta",
    "mu_lambda",
    "mu_delta"
  ),
  learning_2channels = c(
    "mu_alpha",
    "mu_beta",
    "mu_lambda",
    "mu_delta",
    "mu_alpha0",
    "mu_beta0"
  ),
  learning_2channel_instr = c(
    "mu_alpha",
    "mu_beta",
    "mu_lambda",
    "mu_delta",
    "mu_alpha0",
    "mu_beta0"
  )
)
parameter_labels <- c(
  mu_alpha = "alpha",
  mu_beta = "beta",
  mu_lambda = "lambda",
  mu_delta = "delta",
  mu_alpha0 = "alpha[0]",
  mu_beta0 = "beta[0]"
)
reference_values <- c(
  mu_alpha = 1,
  mu_beta = 0,
  mu_lambda = 0,
  mu_delta = 1,
  mu_alpha0 = 1,
  mu_beta0 = 0
)
stopifnot(ANALYSIS_MODEL %in% names(model_parameters))

# ==============================================================================
# 4. FIT FILES
# ==============================================================================

catalogue <- expand.grid(
  group = names(groups),
  model = names(model_labels),
  stringsAsFactors = FALSE
)
catalogue$filename <- paste0(
  unname(file_prefix[catalogue$model]),
  "_",
  groups[catalogue$group],
  ".rdata"
)
stopifnot(nrow(catalogue) == 20L, !anyDuplicated(catalogue$filename))
# Exact names as shown in Finder: four named families with five files each.
# An explicit check prevents accidentally dropping "learning_" from the
# two-channel (non-instruction) filename prefix in future revisions.
files_in_finder <- c(
  "simple_unaware_exp11.rdata",
  "simple_aware_exp11.rdata",
  "simple_aware_exp12.rdata",
  "simple_truthful_exp13.rdata",
  "simple_deceptive_exp13.rdata",
  "learning_unaware_exp11.rdata",
  "learning_aware_exp11.rdata",
  "learning_aware_exp12.rdata",
  "learning_truthful_exp13.rdata",
  "learning_deceptive_exp13.rdata",
  "learning_2channels_unaware_exp11.rdata",
  "learning_2channels_aware_exp11.rdata",
  "learning_2channels_aware_exp12.rdata",
  "learning_2channels_truthful_exp13.rdata",
  "learning_2channels_deceptive_exp13.rdata",
  "learning_2channel_instr_unaware_exp11.rdata",
  "learning_2channel_instr_aware_exp11.rdata",
  "learning_2channel_instr_aware_exp12.rdata",
  "learning_2channel_instr_truthful_exp13.rdata",
  "learning_2channel_instr_deceptive_exp13.rdata"
)
stopifnot(
  length(files_in_finder) == 20L,
  setequal(catalogue$filename, files_in_finder)
)
cat("\nExpected fit files (4 models x 5 groups):\n")
print(catalogue[, c("group", "model", "filename")], row.names = FALSE)
catalogue$path <- file.path(fits_dir, catalogue$filename)
if (any(!file.exists(catalogue$path))) {
  stop(
    "Missing fitted-model files:\n",
    paste(
      catalogue$path[!file.exists(catalogue$path)],
      collapse = "\n"
    )
  )
}
# Identity of every input file also protects against accidentally reusing old LOO caches.
message("Fingerprinting the 20 input files. This can take a few minutes.")
catalogue$md5 <- unname(tools::md5sum(catalogue$path))
write.csv(
  catalogue,
  file.path(table_dir, "input_files.csv"),
  row.names = FALSE
)
# ==============================================================================
# 5. GENERAL HELPERS
# ==============================================================================

issues <- list()
record_issue <- function(group, model, stage, message_text) {
  issues[[length(issues) + 1L]] <<- data.frame(
    group = group,
    model = model,
    stage = stage,
    message = message_text
  )
  write.csv(
    bind_rows(issues),
    file.path(table_dir, "analysis_issues.csv"),
    row.names = FALSE
  )
  message(
    group,
    " / ",
    model,
    " / ",
    stage,
    ": ",
    message_text
  )
}
save_table <- function(x, name) {
  write.csv(
    x,
    file.path(table_dir, paste0(name, ".csv")),
    row.names = FALSE
  )
}
save_plot_both <- function(p, name, width = 11, height = 7) {
  if (SHOW_PLOTS) {
    tryCatch(
      print(p),
      error = function(e) {
        record_issue(
          "all", ANALYSIS_MODEL, "plot display",
          paste(name, conditionMessage(e))
        )
      }
    )
  }
  ggsave(
    file.path(figure_dir, paste0(name, ".png")),
    p,
    width = width,
    height = height,
    dpi = 300,
    bg = "white"
  )
  ggsave(
    file.path(figure_dir, paste0(name, ".pdf")),
    p,
    width = width,
    height = height,
    bg = "white"
  )
}
theme_set(theme_bw(base_size = 12) +
            theme(
              panel.grid.minor = element_blank(),
              legend.position = "bottom",
              strip.background = element_rect(fill = "grey95")
            ))
summary_values <- function(x) {
  data.frame(
    mean = mean(x),
    median = median(x),
    sd = sd(x),
    lower = unname(quantile(x, .025)),
    upper = unname(quantile(x, .975))
  )
}

# ==============================================================================
# 6. LOAD FITS AND IDENTIFY VALID TRIALS
# ==============================================================================

# Recover portable, cached draws from .rdata. Do not guess replacement CSV paths.
load_bundle <- function(path) {
  env <- new.env(parent = globalenv())
  loaded <- load(path, envir = env)
  candidates <- loaded[vapply(
    loaded,
    function(nm) inherits(env[[nm]], "CmdStanMCMC"),
    logical(1)
  )]
  if (length(candidates) > 1L) stop(
    "Expected at most one CmdStanMCMC object in ", path,
    "; found ", length(candidates), "."
  )
  fit <- if (length(candidates) == 1L) env[[candidates]] else NULL
  # Files can contain a CmdStanMCMC, a precomputed loo object, or both.
  list(fit = fit, env = env, loaded_names = loaded)
  
}

# Build the actual observations from the data saved with the fit.
# Vector log_lik is assumed to follow the supplied Stan code: participant-major,
# then chronological trial order, omitting padded trials. Matrix output is indexed
# explicitly. The within-participant ordinal is used because original TrialNumber
# is not generally saved in data_list; stimuli and choices are checked as well.
observation_metadata <- function(env) {
  if (!exists("data_list", envir = env, inherits = FALSE) ||
      !exists("subjs", envir = env, inherits = FALSE)) return(NULL)
  dat <- env$data_list
  required <- c(
    "Tsubj",
    "sample",
    "choice",
    "color",
    "proba"
  )
  if (!all(required %in% names(dat))) return(NULL)
  ids <- as.character(env$subjs)
  if (length(ids) != length(dat$Tsubj) || anyNA(ids) || anyDuplicated(ids)) {
    stop("Participant IDs are missing, duplicated or inconsistent with Tsubj.")
  }
  rows <- vector("list", sum(dat$Tsubj))
  k <- 0L
  for (n in seq_along(ids)) {
    for (t in seq_len(dat$Tsubj[n])) {
      k <- k + 1L
      s <- dat$sample[n,t]
      if (!is.finite(s) || s < 1 || s != as.integer(s)) stop("Invalid sample count.")
      colour <- dat$color[n,t,seq_len(s)]
      probability <- dat$proba[n,t,seq_len(s)]
      choice <- dat$choice[n,t]
      if (!all(colour %in% 1:2) || !choice %in% 1:2 ||
          any(!is.finite(probability)) || any(probability <= 0 | probability >= 1)) {
        stop("Invalid observation data.")
      }
      feedback <- if ("feedback" %in% names(dat)) dat$feedback[n,t] else NA_real_
      evidence <- sum(ifelse(colour == 1, 1, -1) * qlogis(probability))
      rows[[k]] <- data.frame(
        subject = ids[n],
        n = n,
        trial = t,
        choice = choice,
        samples = s,
        colours = paste(colour, collapse = ","),
        reliabilities = paste(
          sprintf("%.12g", probability),
          collapse = ","
        ),
        feedback = feedback,
        net_evidence = evidence
      )
    }
  }
  bind_rows(rows)
}

# Return iterations x chains x valid observations, excluding padded cells.
extract_observation_draws <- function(fit, variable, meta) {
  a <- as.array(fit$draws(
    variables = variable,
    format = "draws_array"
  ))
  nm <- gsub(" ", "", dimnames(a)[[3]])
  vector_pattern <- paste0("^", variable, "\\[([0-9]+)\\]$")
  matrix_pattern <- paste0("^", variable, "\\[([0-9]+),([0-9]+)\\]$")
  if (all(grepl(vector_pattern, nm))) {
    index <- as.integer(sub(vector_pattern, "\\1", nm))
    if (!identical(sort(index), seq_along(index))) stop(
      "Nonconsecutive ",
      variable,
      " indices."
    )
    if (!is.null(meta) && length(index) != nrow(meta)) stop(
      variable,
      " length does not match valid trials."
    )
    return(a[,,order(index),drop = FALSE])
  }
  if (all(grepl(matrix_pattern, nm)) && !is.null(meta)) {
    wanted <- paste0(variable, "[", meta$n, ",", meta$trial, "]")
    index <- match(wanted, nm)
    if (anyNA(index)) stop(
      "Missing valid-trial cells in ",
      variable
    )
    return(a[,,index,drop = FALSE])
  }
  stop(
    "Unsupported ",
    variable,
    " layout or missing trial metadata."
  )
}

# ==============================================================================
# 7. CONVERGENCE DIAGNOSTICS
# ==============================================================================

# Sampler diagnostics may be unavailable when a moved RData file refers to old CSVs.
# Missing diagnostics are recorded explicitly and cannot count as a clean audit.
audit_fit <- function(fit, available, group, model) {
  diagnostic_vars <- available[grepl(
    "^(mu_|sigma_pr\\[|param_raw\\[|params\\[)",
    available
  )]
  diagnostic_vars <- setdiff(diagnostic_vars, "mu_rho")
  # Fixed columns, such as params[,7] = 0.90, have undefined R-hat by construction.
  draws <- fit$draws(
    variables = diagnostic_vars,
    format = "draws_array"
  )
  variable_sd <- apply(as.array(draws), 3, sd)
  fixed <- names(variable_sd)[variable_sd == 0]
  varying <- setdiff(diagnostic_vars, fixed)
  if (!length(varying)) stop("No varying parameters available for diagnostics.")
  stats <- as.data.frame(posterior::summarise_draws(
    posterior::subset_draws(draws, variable = varying)))
  stats$group <- group
  stats$model <- model
  stats$screen_flag <- !is.finite(stats$rhat) | stats$rhat > 1.01 |
    !is.finite(stats$ess_bulk) | stats$ess_bulk < 400 |
    !is.finite(stats$ess_tail) | stats$ess_tail < 400
  sampler <- tryCatch(
    as.data.frame(fit$diagnostic_summary()),
    error = function(e) {
      record_issue(
        group,
        model,
        "sampler diagnostics",
        conditionMessage(e)
      )
      NULL
    }
  )
  sampler_ok <- !is.null(sampler) &&
    all(c(
      "num_divergent",
      "num_max_treedepth",
      "ebfmi"
    ) %in% names(sampler)) &&
    all(is.finite(as.matrix(sampler[c(
      "num_divergent",
      "num_max_treedepth",
      "ebfmi"
    )]))) &&
    all(sampler$num_divergent == 0) && all(sampler$num_max_treedepth == 0) && all(sampler$ebfmi >= .3)
  if (!is.null(sampler)) {
    sampler$group <- group
    sampler$model <- model
  }
  overview <- data.frame(
    group = group,
    model = model,
    max_rhat = max(stats$rhat, na.rm = TRUE),
    min_ess_bulk = min(stats$ess_bulk, na.rm = TRUE),
    min_ess_tail = min(stats$ess_tail, na.rm = TRUE),
    flagged_parameters = sum(stats$screen_flag),
    fixed_columns_excluded = paste(fixed, collapse = "; "),
    sampler_available = !is.null(sampler),
    sampler_screen_passed = sampler_ok,
    diagnostics_passed = !any(stats$screen_flag) && sampler_ok
  )
  list(
    model_parameters = stats,
    sampler = sampler,
    overview = overview
  )
}

# ==============================================================================
# 8. USE EXISTING SAVED LOO, FALLING BACK TO COMPUTATION
# ==============================================================================

# The saved LOO files use their own exact names, shown in Finder.
# In particular: fitted model "learning_2channels_..." -> saved LOO "2channels_...".
loo_prefix <- c(
  simple = "simple",
  learning = "learning",
  learning_2channels = "2channels",
  learning_2channel_instr = "learning_2channel_instr"
)
loo_file_candidates <- function(row) {
  filename <- paste0(loo_prefix[[row$model]], "_",
                     groups[[row$group]], ".rdata")
  path <- file.path(LOO_DIR, "exp11_unaware", filename)
  if (file.exists(path)) return(path)
  character(0)
}

# LOO objects can have been saved directly as RDS, inside a named list,
# or as one of the objects in an RData file.
collect_loo_objects <- function(x, depth = 0L) {
  if (inherits(x, "loo")) return(list(x))
  if (depth >= 4L || !is.list(x)) return(list())
  out <- list()
  for (item in x) {
    out <- c(out, collect_loo_objects(item, depth + 1L))
    if (length(out) > 30L) break
  }
  out
}

read_saved_loo <- function(path) {
  if (grepl("\\.rds$", path, ignore.case = TRUE)) {
    container <- readRDS(path)
  } else {
    e <- new.env(parent = globalenv())
    loaded <- load(path, envir = e)
    container <- mget(loaded, envir = e, inherits = FALSE)
  }
  objs <- collect_loo_objects(container)
  if (length(objs) != 1L) stop("Expected exactly one loo object in ", path,
                               "; found ", length(objs), ".")
  obj <- objs[[1]]
  if (is.null(obj$pointwise) || !is.matrix(obj$pointwise) ||
      !all(c("elpd_loo", "p_loo") %in% rownames(obj$estimates))) {
    stop("Saved object lacks valid pointwise LOO or estimate components: ", path)
  }
  # Occasionally saved results contain their original observation metadata.
  metadata <- NULL
  if (is.list(container) && !inherits(container, "loo")) {
    if (is.data.frame(container$metadata)) metadata <- container$metadata
    if (is.null(metadata) && is.list(container$result) &&
        is.data.frame(container$result$metadata)) metadata <- container$result$metadata
  }
  list(loo = obj, metadata = metadata)
}

load_saved_loo_for_fit <- function(row) {
  candidates <- loo_file_candidates(row)
  if (!length(candidates)) return(NULL)
  if (length(candidates) > 1L) stop(
    "Ambiguous saved LOO objects for ", row$model, "/", row$group,
    ". Keep a single matching object or specify its path:\n",
    paste(candidates, collapse = "\n"))
  path <- candidates[[1]]
  loaded <- read_saved_loo(path)
  result <- list(
    loo = loaded$loo,
    metadata = loaded$metadata,
    draws = NA_integer_,
    source = path,
    # Only explicit saved metadata can establish association of LOO rows with
    # concrete trials. Metadata inferred later from the fit is NOT verification.
    order_verified = !is.null(loaded$metadata)
  )
  message("Using saved LOO for ", row$group, " / ", row$model,
          " from ", basename(path))
  result
}

compute_loo <- function(fit, meta, row) {
  cache_path <- file.path(cache_dir,
                          paste0(row$model, "_", row$group, ".rds"))
  signature <- list(version = 4L, md5 = row$md5,
                    loo_version = as.character(packageVersion("loo")))
  if (file.exists(cache_path)) {
    cached <- tryCatch(readRDS(cache_path), error = function(e) NULL)
    if (!is.null(cached) && identical(cached$signature, signature))
      return(cached$result)
  }
  if (is.null(fit)) stop("No CmdStanMCMC object and no saved LOO object.")
  a <- extract_observation_draws(fit, "log_lik", meta)
  if (any(!is.finite(a))) stop("Non-finite log_lik values.")
  if (!is.null(meta) && dim(a)[3] != nrow(meta))
    stop("log_lik/valid-trial count mismatch.")
  centered <- sweep(a, 3, apply(a, 3, max), "-")
  r_eff <- loo::relative_eff(exp(centered), cores = LOO_CORES)
  rm(centered)
  obj <- loo::loo(a, r_eff = r_eff, cores = LOO_CORES)
  result <- list(
    loo = obj,
    metadata = meta,
    draws = dim(a)[1] * dim(a)[2],
    source = "recomputed_from_fit_log_lik",
    # Only a generated vector with explicit saved observation ordering can
    # establish pointwise trial identity. See observation_metadata() notes.
    order_verified = !is.null(meta)
  )
  saveRDS(list(signature = signature, result = result), cache_path)
  result
}

# Search the *exact named .rdata fit file* for an embedded loo object.
# The filenames in Finder do not tell us whether those files actually contain LOO.
load_embedded_loo <- function(bundle, row, meta) {
  names_to_check <- setdiff(bundle$loaded_names,
                            bundle$loaded_names[vapply(bundle$loaded_names,
                                                       function(n) inherits(bundle$env[[n]], "CmdStanMCMC"),
                                                       logical(1))])
  found <- list()
  for (nm in names_to_check) {
    z <- collect_loo_objects(bundle$env[[nm]])
    if (length(z)) found <- c(found, z)
  }
  if (!length(found)) return(NULL)
  if (length(found) != 1L) stop("More than one embedded loo result in ",
                                row$filename, "; cannot select one safely.")
  obj <- found[[1L]]
  if (!is.matrix(obj$pointwise) ||
      !all(c("elpd_loo", "p_loo") %in% rownames(obj$estimates)))
    stop("Embedded LOO object has incomplete components in ", row$filename)
  if (!is.null(meta) && nrow(obj$pointwise) != nrow(meta))
    stop("Embedded LOO observations do not match saved data in ", row$filename)
  list(loo = obj, metadata = meta, draws = NA_integer_,
       source = paste0("embedded in ", row$filename),
       order_verified = FALSE)
}

# Create an explicit inventory before any model comparisons.
loo_input_manifest <- bind_rows(lapply(seq_len(nrow(catalogue)), function(i) {
  row <- catalogue[i, ]
  candidates <- loo_file_candidates(row)
  data.frame(group = row$group, model = row$model,
             n_matches = length(candidates),
             matched_paths = paste(candidates, collapse = "; "))
}))
save_table(loo_input_manifest, "saved_loo_input_manifest")
print(loo_input_manifest[, c("group", "model", "n_matches")], row.names = FALSE)

# ==============================================================================
# 9. READ THE FITS AND EXTRACT RESULTS
# ==============================================================================

# Process one large file at a time to avoid retaining all 20 fitted models.
all_draws <- list()
all_diagnostics <- list()
all_sampler <- list()
all_overviews <- list()
fixed_audit <- list()
loo_results <- list()
for (i in seq_len(nrow(catalogue))) {
  row <- catalogue[i, ]
  group <- row$group
  model <- row$model
  key <- paste(group, model, sep = "/")
  message("[", i, "/", nrow(catalogue), "] ", row$filename)
  
  # Read the exact named input independently of plotting/parameter diagnostics.
  bundle <- tryCatch(load_bundle(row$path), error = function(e) {
    record_issue(group, model, "open RData", conditionMessage(e))
    NULL
  })
  if (is.null(bundle)) next
  fit <- bundle$fit
  meta <- tryCatch(observation_metadata(bundle$env), error = function(e) {
    record_issue(group, model, "trial metadata", conditionMessage(e))
    NULL
  })
  
  if (RUN_LOO) {
    # In this order: embedded in exact .rdata; separately saved LOO;
    # recompute from that fit's log_lik. Each attempt is documented.
    z <- tryCatch(load_embedded_loo(bundle, row, meta), error = function(e) {
      record_issue(group, model, "embedded LOO", conditionMessage(e))
      NULL
    })
    if (is.null(z)) {
      z <- tryCatch(load_saved_loo_for_fit(row), error = function(e) {
        record_issue(group, model, "saved LOO", conditionMessage(e))
        NULL
      })
    }
    if (!is.null(z) && !is.null(meta)) {
      if (nrow(z$loo$pointwise) != nrow(meta)) {
        record_issue(group, model, "LOO alignment",
                     "Saved LOO observation count differs from fitted data; rebuilding.")
        z <- NULL
      } else if (is.null(z$metadata)) {
        z$metadata <- meta
        z$order_verified <- FALSE
      } else {
        fields <- c("subject", "trial", "choice", "samples",
                    "colours", "reliabilities")
        if (!all(fields %in% names(z$metadata)) ||
            !isTRUE(all.equal(z$metadata[fields], meta[fields],
                              check.attributes = FALSE))) {
          record_issue(group, model, "LOO alignment",
                       "Saved LOO metadata disagrees with fitted observations; rebuilding.")
          z <- NULL
        }
      }
    }
    if (is.null(z)) {
      z <- tryCatch(compute_loo(fit, meta, row), error = function(e) {
        record_issue(group, model, "LOO reconstruction", conditionMessage(e))
        NULL
      })
    }
    loo_results[[key]] <- z
  }
  
  # The five-group parameter figures are computed only for the instruction
  # model. Other models may have different parameter names/definitions; those
  # differences cannot prevent their LOO evaluation above.
  if (!is.null(fit)) {
    tryCatch({
      expected <- model_parameters[[model]]
      d <- as.data.frame(posterior::as_draws_df(
        fit$draws(variables = expected)))
      missing <- setdiff(expected, names(d))
      if (length(missing)) stop(
        "Missing group parameter draws: ", paste(missing, collapse = ", "))
      if (any(!is.finite(as.matrix(d[expected]))))
        stop("Non-finite group parameter draws.")
      d$group <- group
      d$model <- model
      all_draws[[key]] <- d
      
      # Extract available fitted-model parameters, then audit sampler if possible.
      available <- posterior::variables(fit$draws())
      if ("mu_eta" %in% available)
        record_issue(group, model, "model specification",
                     "This fit contains mu_eta: verify its definition before comparing parameters.")
      audit <- audit_fit(fit, available, group, model)
      all_diagnostics[[key]] <- audit$model_parameters
      all_sampler[[key]] <- audit$sampler
      all_overviews[[key]] <- audit$overview
      if (!isTRUE(audit$overview$diagnostics_passed))
        record_issue(group, model, "convergence",
                     "Convergence screen did not pass or sampler diagnostics unavailable.")
      for (p in intersect(c("mu_rho", "Delta"), available)) {
        x <- as.numeric(fit$draws(variables = p, format = "draws_matrix"))
        fixed_audit[[paste(key, p)]] <- data.frame(
          group = group, model = model, parameter = p,
          minimum = min(x), maximum = max(x), fixed = length(unique(x)) == 1L)
        if (model == "learning_2channel_instr" &&
            ((p == "mu_rho" && any(abs(x - .9) > 1e-8)) || p == "Delta")) {
          record_issue(group, model, "instruction specification",
                       paste(p, "differs from fixed-rho/no-Delta: check original Stan model."))
        }
      }
    }, error = function(e) {
      record_issue(group, model, "parameter analysis", conditionMessage(e))
    })
  } else {
    record_issue(group, model, "parameter analysis",
                 "No CmdStanMCMC object in .rdata; cannot extract parameter draws.")
  }
  rm(bundle, fit, meta)
  invisible(gc())
}

# Save an audit showing which of the 20 LOO objects is actually present.
loo_loaded_manifest <- bind_rows(lapply(seq_len(nrow(catalogue)), function(i) {
  row <- catalogue[i, ]
  key <- paste(row$group, row$model, sep = "/")
  z <- loo_results[[key]]
  data.frame(group = row$group, model = row$model,
             loaded = !is.null(z),
             n_obs = if (is.null(z)) NA_integer_ else nrow(z$loo$pointwise),
             source = if (is.null(z)) "NOT LOADED" else z$source,
             order_verified = if (is.null(z)) FALSE else isTRUE(z$order_verified),
             metadata_available = if (is.null(z)) FALSE else !is.null(z$metadata))
}))
save_table(loo_loaded_manifest, "loo_loaded_manifest")
message("LOO objects loaded: ", sum(loo_loaded_manifest$loaded), "/20")
print(loo_loaded_manifest[, c("group", "model", "loaded", "source")],
      row.names = FALSE)

# ==============================================================================
# 10. NUMERICAL CHECKS
# ==============================================================================

# Diagnostics for every available model and group.
diagnostic_table <- bind_rows(all_diagnostics)
sampler_table <- bind_rows(all_sampler)
diagnostic_overview <- bind_rows(all_overviews)
save_table(
  diagnostic_table,
  "parameter_diagnostics_all_models"
)
save_table(
  sampler_table,
  "sampler_diagnostics_all_models"
)
save_table(diagnostic_overview, "diagnostic_overview")
save_table(
  bind_rows(fixed_audit),
  "instruction_parameter_audit"
)


# ==============================================================================
# 18. FOUR-MODEL LOO COMPARISON WITHIN EACH GROUP
# ==============================================================================

# LOO summaries and comparisons. All comparisons are within group.
# Available trial metadata are checked across fits. Without metadata, comparison
# assumes identical saved observation order and is explicitly marked provisional.
loo_scores <- list()
pareto_rows <- list()
loo_comparisons <- list()
for (key in names(loo_results)) {
  result <- loo_results[[key]]
  if (is.null(result)) next
  tokens <- strsplit(key, "/", fixed = TRUE)[[1]]
  g <- tokens[1]
  m <- tokens[2]
  obj <- result$loo
  k <- tryCatch(loo::pareto_k_values(obj), error = function(e) {
    record_issue(g, m, "Pareto diagnostics", conditionMessage(e))
    NULL
  })
  if (is.null(k)) next
  # Old saved LOO objects may not retain the posterior draw count.
  # Use Pareto-k 0.7 as a conservative universal screening threshold.
  threshold <- if (is.finite(result$draws) && result$draws > 10)
    min(.7, 1 - 1 / log10(result$draws)) else .7
  overview <- filter(diagnostic_overview, group == g, model == m)
  reliable <- all(is.finite(k)) && all(k <= threshold) &&
    nrow(overview) == 1 && isTRUE(overview$diagnostics_passed)
  loo_scores[[key]] <- data.frame(
    group = g,
    model = m,
    elpd_loo = obj$estimates["elpd_loo","Estimate"],
    elpd_se = obj$estimates["elpd_loo","SE"],
    p_loo = obj$estimates["p_loo","Estimate"],
    looic = obj$estimates["looic","Estimate"],
    n_observations = length(k),
    max_pareto_k = max(k),
    k_threshold = threshold,
    n_k_bad = sum(!is.finite(k) | k > threshold),
    n_k_above_1 = sum(k > 1, na.rm = TRUE),
    metadata_available = !is.null(result$metadata),
    diagnostics_and_psis_passed = reliable
  )
  pareto_rows[[key]] <- data.frame(
    group = g,
    model = m,
    observation = seq_along(k),
    pareto_k = k,
    threshold = threshold
  )
}
score_table <- bind_rows(loo_scores)
save_table(score_table, "loo_scores_and_diagnostics")
save_table(
  bind_rows(pareto_rows),
  "loo_pareto_k_by_observation"
)
for (g in names(groups)) {
  keys <- paste(g, names(model_labels), sep = "/")
  if (!all(keys %in% names(loo_results)) ||
      any(vapply(loo_results[keys], is.null, logical(1)))) {
    if (RUN_LOO) record_issue(
      g,
      "all",
      "comparison",
      "Four valid LOO objects are required. See per-fit issues."
    )
    next
  }
  results <- loo_results[keys]
  n_observations <- vapply(results, function(x) nrow(x$loo$pointwise), integer(1))
  if (length(unique(n_observations)) != 1L) {
    record_issue(g, "all", "comparison", "Different observation counts: comparison not possible.")
    next
  }
  metadata_verified <- all(vapply(results, function(x) !is.null(x$metadata), logical(1)))
  available_metadata <- results[vapply(results, function(x)
    !is.null(x$metadata), logical(1))]
  core <- c("subject", "trial", "choice", "samples", "colours", "reliabilities")
  baseline <- if (length(available_metadata))
    available_metadata[[1]]$metadata else NULL
  same <- if (length(available_metadata)) vapply(available_metadata, function(x) {
    all(core %in% names(x$metadata)) &&
      isTRUE(all.equal(x$metadata[core], baseline[core],
                       check.attributes = FALSE))
  }, logical(1)) else TRUE
  feedback <- lapply(available_metadata, function(x) x$metadata$feedback)
  feedback <- feedback[vapply(feedback, function(x) !is.null(x) &&
                                all(is.finite(x)), logical(1))]
  same_feedback <- length(feedback) < 2 ||
    all(vapply(feedback, identical, logical(1), feedback[[1]]))
  if (!all(same) || !same_feedback) {
    record_issue(g, "all", "comparison",
                 "Different participant/trial order, stimuli, choices or feedback. LOO ranking blocked.")
    next
  }
  objects <- setNames(
    lapply(results, function(x) x$loo),
    names(model_labels)
  )
  cmp <- tryCatch(as.data.frame(loo::loo_compare(objects)),
                  error = function(e) {
                    record_issue(g, "all", "loo_compare", conditionMessage(e))
                    NULL
                  })
  if (is.null(cmp)) next
  cmp$model <- rownames(cmp)
  cmp$group <- g
  cmp <- left_join(
    cmp,
    filter(score_table, group == g) %>%
      select(group, model, n_observations, max_pareto_k,
             n_k_bad, n_k_above_1, diagnostics_and_psis_passed),
    by = c("group", "model")
  )
  source_order_verified <- all(vapply(results, function(x)
    isTRUE(x$order_verified), logical(1)))
  cmp$metadata_verified <- metadata_verified
  cmp$source_order_verified <- source_order_verified
  cmp$comparison_reliable <- metadata_verified && source_order_verified &&
    all(cmp$diagnostics_and_psis_passed)
  if (!source_order_verified || !metadata_verified) {
    record_issue(g, "all", "LOO verification",
                 "PROVISIONAL: saved LOO row order could not be independently verified against participant/trial metadata. Verify the original saved LOO generation code before interpreting SEs/rankings.")
  }
  # Stacking weights are descriptive and are not model probabilities.
  weights <- tryCatch(loo::loo_model_weights(objects, method = "stacking"),
                      error = function(e) {
                        record_issue(g, "all", "LOO stacking", conditionMessage(e))
                        NULL
                      })
  cmp$stacking_weight <- if (is.null(weights)) NA_real_ else
    unname(weights[match(cmp$model, names(weights))])
  cmp$rank <- seq_len(nrow(cmp))
  loo_comparisons[[g]] <- cmp
  save_table(cmp, paste0("loo_comparison_", g))
  p <- ggplot(cmp, aes(x = factor(model, names(model_labels)),
                       y = elpd_diff)) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_col(fill = unname(group_cols[g]), colour = "black", width = 0.75) +
    geom_errorbar(aes(ymin = elpd_diff - se_diff,
                      ymax = elpd_diff + se_diff), width = 0.20) +
    scale_x_discrete(labels = model_axis) +
    labs(x = "Model", y = expression(Delta*"ELPD (vs best model)"),
         title = paste("LOO model comparison -", group_labels[g])) +
    theme(axis.text.x = element_text(angle = 35, hjust = 1))
  save_plot_both(p, paste0("loo_comparison_", g), 10, 6)
  print(cmp[, intersect(c(
    "model", "elpd_diff", "se_diff", "elpd_loo", "n_k_bad",
    "comparison_reliable", "stacking_weight"
  ), names(cmp)), drop = FALSE])
}
save_table(
  bind_rows(loo_comparisons),
  "loo_comparisons_all_groups"
)


# All four models together, with one panel per group.
comparison_table <- bind_rows(loo_comparisons)
if (nrow(comparison_table)) {
  comparison_table$group <- factor(comparison_table$group, levels = names(groups))
  p_loo_all <- ggplot(
    comparison_table,
    aes(x = factor(model, levels = names(model_labels)),
        y = elpd_diff, fill = group)
  ) +
    geom_hline(yintercept = 0, linetype = "dashed") +
    geom_col(width = 0.8, colour = "black") +
    geom_errorbar(aes(ymin = elpd_diff - se_diff,
                      ymax = elpd_diff + se_diff), width = .18) +
    facet_wrap(~ group, nrow = 1,
               labeller = as_labeller(group_labels)) +
    scale_fill_manual(values = group_cols, guide = "none") +
    scale_x_discrete(labels = c("Simple", "Learning",
                                "Two channels", "Instruction")) +
    labs(x = "Model", y = expression(Delta*"ELPD (vs best model)"),
         title = "LOO Model Comparison") +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
          strip.text = element_text(face = "bold", size = 11),
          panel.grid.major.x = element_blank())
  save_plot_both(p_loo_all, "loo_comparison_all_models_five_groups", 15, 9)
} else if (RUN_LOO) {
  warning("No LOO comparison could be produced. See tables/analysis_issues.csv for the specific failures.")
}

# ==============================================================================
# 11. GROUP-LEVEL POSTERIOR DRAWS AND SUMMARIES
# ==============================================================================

# Main parameter inference uses named generated quantities exactly as saved.
# For nonlinear transforms mu_alpha etc. are transformed group locations,
# not arithmetic population means or averages of fitted participant estimates.
all_models_draws_wide <- bind_rows(all_draws)
if (!nrow(all_models_draws_wide)) stop("No readable fits. Inspect input files and the messages above.")
all_models_draws_long <- all_models_draws_wide %>%
  pivot_longer(
    any_of(names(parameter_labels)),
    names_to = "parameter",
    values_to = "value",
    values_drop_na = TRUE
  )
posterior_summary_all_models <- all_models_draws_long %>%
  group_by(group, model, parameter) %>%
  summarise(
    mean = mean(value),
    median = median(value),
    sd = sd(value),
    lower = quantile(value, .025),
    upper = quantile(value, .975),
    .groups = "drop"
  )
save_table(
  posterior_summary_all_models,
  "group_parameter_summaries_all_models"
)
draws_long <- filter(
  all_models_draws_long,
  model == ANALYSIS_MODEL
)
if (!all(names(groups) %in% draws_long$group)) {
  stop(
    "Main-model analysis requires all five readable groups. See tables/analysis_issues.csv. ",
    "Per-fit LOO results already computed are retained in loo_cache."
  )
}
draws_long$group <- factor(draws_long$group, names(groups))
draws_long$parameter <- factor(
  draws_long$parameter,
  model_parameters[[ANALYSIS_MODEL]]
)
posterior_summary <- filter(
  posterior_summary_all_models,
  model == ANALYSIS_MODEL
)
posterior_summary$group <- factor(posterior_summary$group, names(groups))
reference_df <- data.frame(
  parameter = model_parameters[[ANALYSIS_MODEL]],
  reference = unname(reference_values[model_parameters[[ANALYSIS_MODEL]]])
)
posterior_summary <- left_join(
  posterior_summary,
  reference_df,
  by = "parameter"
)
save_table(
  posterior_summary,
  "main_model_parameter_summary"
)
writeup <- posterior_summary %>%
  mutate(result = sprintf("%.3f [%.3f, %.3f]", mean, lower, upper)) %>%
  select(group, parameter, result) %>%
  pivot_wider(
    names_from = parameter,
    values_from = result
  )
save_table(writeup, "main_model_writeup_mean_95CrI")

# ==============================================================================
# 12. PARAMETER POSTERIOR FIGURES
# ==============================================================================

p <- ggplot(
  draws_long,
  aes(
    value,
    fill = group,
    colour = group
  )
) +
  geom_histogram(
    aes(y = after_stat(density)),
    bins = 60,
    position = "identity",
    alpha = .42
  ) +
  geom_vline(
    data = reference_df,
    aes(xintercept = reference),
    inherit.aes = FALSE,
    linetype = 2
  ) +
  facet_wrap(
    ~parameter,
    scales = "free",
    nrow = 1,
    labeller = labeller(parameter = as_labeller(parameter_labels, label_parsed))
  ) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  labs(
    x = "Transformed group location",
    y = "Posterior density",
    colour = NULL,
    fill = NULL,
    title = unname(model_labels[ANALYSIS_MODEL])
  )
save_plot_both(p, "main_parameter_posteriors", 16, 5)
p <- ggplot(
  posterior_summary,
  aes(
    group,
    mean,
    colour = group
  )
) +
  geom_hline(
    aes(yintercept = reference),
    linetype = 2,
    colour = "grey60"
  ) +
  geom_linerange(
    aes(
      ymin = lower,
      ymax = upper
    ),
    linewidth = .8
  ) +
  geom_point(size = 2.5) +
  facet_wrap(
    ~parameter,
    scales = "free_y",
    ncol = 3,
    labeller = labeller(parameter = as_labeller(parameter_labels, label_parsed))
  ) +
  scale_colour_manual(values = group_cols) +
  labs(
    x = NULL,
    y = "Posterior mean and 95% CrI",
    title = "Group parameter estimates"
  ) +
  theme(legend.position = "none")
save_plot_both(p, "main_parameter_intervals", 11, 7)

# ==============================================================================
# 13. POSTERIOR BOXPLOTS
# ==============================================================================

# Each box summarises posterior draws of a group parameter.
# Box = median and interquartile range; whiskers = 1.5 x IQR.
# The interval figure above separately shows 95% credible intervals.

p_boxplots <- ggplot(
  draws_long,
  aes(
    x = group,
    y = value,
    fill = group
  )
) +
  geom_hline(
    data = reference_df,
    aes(yintercept = reference),
    colour = "grey60",
    linetype = "dashed"
  ) +
  geom_boxplot(
    width = 0.65,
    outlier.shape = NA,
    alpha = 0.8
  ) +
  facet_wrap(
    ~parameter,
    scales = "free_y",
    ncol = 3,
    labeller = labeller(
      parameter = as_labeller(parameter_labels, label_parsed)
    )
  ) +
  scale_fill_manual(values = group_cols) +
  labs(
    x = NULL,
    y = "Transformed group parameter",
    title = "Posterior parameter boxplots",
    subtitle = "Boxes show posterior uncertainty in group parameters"
  ) +
  theme(legend.position = "none")

save_plot_both(
  p_boxplots,
  "main_parameter_boxplots",
  11,
  7
)

# ==============================================================================
# 14. LAMBDA POSTERIOR DISTRIBUTIONS
# ==============================================================================

lambda_draws <- draws_long %>%
  filter(parameter == "mu_lambda")

p_lambda <- ggplot(
  lambda_draws,
  aes(
    x = value,
    fill = group,
    colour = group
  )
) +
  geom_density(
    alpha = 0.20,
    linewidth = 0.8,
    trim = TRUE
  ) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed",
    colour = "grey40"
  ) +
  scale_fill_manual(
    values = group_cols,
    labels = group_labels
  ) +
  scale_colour_manual(
    values = group_cols,
    labels = group_labels
  ) +
  labs(
    x = expression(lambda),
    y = "Posterior density",
    fill = NULL,
    colour = NULL,
    title = "Recency parameter distributions"
  )

save_plot_both(
  p_lambda,
  "main_lambda_distribution",
  10,
  6
)

# ==============================================================================
# 15. DESCRIPTIVE REFERENCE-VALUE PROBABILITIES
# ==============================================================================

# Descriptive reference probabilities, with explicit boundary cautions in the notes.
reference_stats <- draws_long %>%
  mutate(reference = unname(reference_values[as.character(parameter)])) %>%
  group_by(group, parameter, reference) %>%
  summarise(
    probability_above = mean(value > reference),
    probability_below = mean(value < reference),
    .groups = "drop"
  )
save_table(
  reference_stats,
  "main_reference_probabilities_descriptive"
)

# ==============================================================================
# 16. BETWEEN-GROUP POSTERIOR DIFFERENCES
# ==============================================================================

# Independent posterior differences. Preserve within-group parameter dependence in
# curves below. Group contrasts use independent random permutations, not t-tests on draws.
contrasts <- list()
for (par in model_parameters[[ANALYSIS_MODEL]]) {
  eligible <- names(groups)[names(groups) %in% as.character(draws_long$group)]
  if (length(eligible) < 2) next
  for (pair in combn(eligible, 2, simplify = FALSE)) {
    x <- draws_long$value[draws_long$group == pair[1] & draws_long$parameter == par]
    y <- draws_long$value[draws_long$group == pair[2] & draws_long$parameter == par]
    n <- min(length(x), length(y))
    difference <- x[sample.int(length(x), n)] - y[sample.int(length(y), n)]
    out <- cbind(
      data.frame(
        parameter = par,
        group1 = pair[1],
        group2 = pair[2]
      ),
      summary_values(difference)
    )
    out$probability_group1_greater <- mean(difference > 0)
    out$probability_direction <- max(mean(difference > 0), mean(difference < 0))
    out$CrI_excludes_zero <- out$lower > 0 | out$upper < 0
    contrasts[[length(contrasts) + 1L]] <- out
  }
}
posterior_pairwise <- bind_rows(contrasts)
save_table(
  posterior_pairwise,
  "main_all_pairwise_group_contrasts"
)
if (nrow(posterior_pairwise)) {
  posterior_pairwise$comparison <- paste(
    posterior_pairwise$group1,
    "-",
    posterior_pairwise$group2
  )
  p <- ggplot(
    posterior_pairwise,
    aes(
      mean,
      comparison,
      colour = CrI_excludes_zero
    )
  ) +
    geom_vline(xintercept = 0, linetype = 2) +
    geom_segment(aes(
      x = lower,
      xend = upper,
      yend = comparison
    )) +
    geom_point() +
    facet_wrap(
      ~parameter,
      scales = "free_x",
      ncol = 3
    ) +
    scale_colour_manual(values = c("FALSE" = "grey45", "TRUE" = "#2166AC")) +
    labs(
      x = "Group 1 minus group 2, posterior mean and 95% CrI",
      y = NULL,
      colour = "Interval excludes zero",
      title = "Between-group differences",
      subtitle = "Marginal intervals; exploratory comparisons without simultaneous coverage"
    )
  save_plot_both(p, "main_pairwise_contrasts", 13, 9)
}

# ==============================================================================
# 16B. READABLE POSTERIOR STATISTICS FOR ALL FIVE GROUPS
# ==============================================================================

# Group means, medians, 95% CrIs, posterior probability relative to reference,
# and pairwise contrasts. These are posterior probabilities, NOT p-values.
reference_stats_all <- posterior_summary %>%
  left_join(reference_stats %>%
              mutate(group = as.character(group), parameter = as.character(parameter)) %>%
              select(group, parameter, probability_above, probability_below),
            by = c("group", "parameter")) %>%
  mutate(
    group = as.character(group),
    formatted_estimate = sprintf("%.3f [%.3f, %.3f]", mean, lower, upper),
    interval_excludes_reference = lower > reference | upper < reference
  ) %>%
  arrange(parameter, group)
save_table(reference_stats_all, "main_parameter_statistics_full")

pairwise_writeup <- posterior_pairwise %>%
  mutate(
    contrast = paste0(group1, " - ", group2),
    formatted_difference = sprintf("%.3f [%.3f, %.3f]", mean, lower, upper),
    posterior_probability_difference_positive = probability_group1_greater
  ) %>%
  arrange(parameter, group1, group2)
save_table(pairwise_writeup, "main_pairwise_statistics_full")

cat("\n==== GROUP PARAMETER STATISTICS (mean [95% CrI]) ====\n")
print(writeup, row.names = FALSE)
cat("\n==== PAIRWISE CONTRAST STATISTICS ====\n")
print(pairwise_writeup[, c("parameter", "contrast", "formatted_difference",
                           "posterior_probability_difference_positive", "CrI_excludes_zero")],
      row.names = FALSE)

# ==============================================================================
# 17. RELIABILITY, PRIOR AND TEMPORAL-WEIGHT CURVES
# ==============================================================================

draws_wide <- filter(
  all_models_draws_wide,
  model == ANALYSIS_MODEL
)

curves <- list()
for (g in unique(draws_wide$group)) {
  d <- filter(draws_wide, group == g)
  definitions <- list(
    reliability = list(
      x = sort(unique(c(seq(0, 100, by = .2), 50, 55, 65))),
      fun = function(x) {
        # Model equation: alpha * logit(stated probability) + beta.
        # The inverse-logit converts back to subjective probability.
        # Values outside 50-65% are mathematical extrapolations; the
        # experiment presented only 50%, 55% and 65% reliability.
        p <- pmin(pmax(x / 100, 1e-12), 1 - 1e-12)
        y <- 100 * plogis(d$mu_alpha * qlogis(p) + d$mu_beta)
        if (x == 0) y[] <- 0
        if (x == 100) y[] <- 100
        y
      }
    ),
    recency = list(
      x = 1:6,
      fun = function(x) exp(d$mu_lambda * (x - 6))
    )
  )
  if (all(c("mu_alpha0", "mu_beta0") %in% model_parameters[[ANALYSIS_MODEL]])) {
    definitions$prior <- list(
      x = seq(.01, .99, length.out = 99),
      fun = function(x) plogis(d$mu_alpha0 * qlogis(x) + d$mu_beta0)
    )
  }
  for (kind in names(definitions)) {
    spec <- definitions[[kind]]
    curves[[paste(g,kind)]] <- bind_rows(lapply(
      spec$x,
      function(x) {
        cbind(
          data.frame(
            group = g,
            kind = kind,
            x = x
          ),
          summary_values(spec$fun(x))
        )
      }
    ))
  }
}
curve_table <- bind_rows(curves)
save_table(curve_table, "main_transformation_curves")
curve_titles <- c(
  reliability = "Reliability distortion",
  recency = "Six-sample temporal weights",
  prior = "Isolated prior-channel transformation"
)
curve_x <- c(
  reliability = "Objective probability (%)",
  recency = "Sample position",
  prior = "Learned P(Blue), V_B"
)
curve_y <- c(
  reliability = "Subjective probability (%)",
  recency = "Weight relative to sample 6",
  prior = "Inverse-logit transformed prior contribution"
)
for (kind in unique(curve_table$kind)) {
  plot_data <- filter(curve_table, .data$kind == .env$kind)
  p <- ggplot(
    plot_data,
    aes(
      x,
      mean,
      colour = group,
      fill = group
    )
  ) +
    geom_ribbon(
      aes(
        ymin = lower,
        ymax = upper
      ),
      alpha = .12,
      colour = NA
    ) +
    geom_line(linewidth = .8) +
    scale_colour_manual(values = group_cols, labels = group_labels) +
    scale_fill_manual(values = group_cols, labels = group_labels) +
    labs(
      x = curve_x[kind],
      y = curve_y[kind],
      colour = NULL,
      fill = NULL,
      title = curve_titles[kind],
      subtitle = "Posterior mean and pointwise 95% credible intervals"
    )
  if (kind %in% c("reliability", "prior")) p <- p +
    geom_abline(slope = 1, intercept = 0, linetype = 2)
  if (kind == "reliability") {
    # Full probability distortion curve, as in the original alpha/beta plot:
    # the diagonal is the optimal identity; centre is an uninformative cue.
    # Experimental adviser reliability values were 50%, 55% and 65%.
    dots <- filter(plot_data, x %in% c(50, 55, 65))
    p <- p +
      geom_vline(xintercept = 50, colour = "grey75", linetype = 3) +
      geom_hline(yintercept = 50, colour = "grey75", linetype = 3) +
      geom_errorbar(data = dots,
                    aes(ymin = lower, ymax = upper),
                    width = .5, linewidth = .6, show.legend = FALSE) +
      geom_point(data = dots, size = 2.6, show.legend = FALSE) +
      scale_x_continuous(limits = c(0, 100),
                         breaks = c(0, 25, 50, 55, 65, 75, 100),
                         expand = expansion(mult = 0)) +
      scale_y_continuous(limits = c(0, 100),
                         breaks = seq(0, 100, 25),
                         expand = expansion(mult = 0)) +
      coord_fixed(ratio = 1) +
      labs(subtitle = paste(
        "Dashed diagonal = no distortion; markers = 50%, 55%, 65% reliabilities",
        "(mean and pointwise 95% CrI)")) +
      theme(axis.title = element_text(size = 13, face = "bold"))
    save_table(dots, "distorted_reliability_50_55_65")
  }
  
  if (kind == "recency") p <- p +
    geom_point() +
    scale_x_continuous(breaks = 1:6)
  save_plot_both(p, paste0("main_", kind), 10, 6)
}

# ==============================================================================
# 19. SAVE ANALYSIS NOTES AND SESSION INFORMATION
# ==============================================================================

save_table(if (length(issues)) bind_rows(issues) else
  data.frame(group = character(), model = character(),
             stage = character(), message = character()),
  "analysis_issues")
notes <- c(
  "Interpretation and verification",
  "Group labels: IU implicit unaware; IA implicit aware; EU explicit undirected; ET explicit true; ED explicit deceptive.",
  "Group inference uses the named mu_* outputs. No mu_pr index or transformation is guessed.",
  "Nonlinear transformed group locations are not arithmetic population means.",
  "rho=0.90 is fixed in the supplied model; it has no posterior uncertainty. Delta and eta are absent.",
  "Audit any instruction-parameter warning against the exact Stan source used for that fit.",
  "Pairwise group contrasts assume independent fits with comparable parameter definitions and priors.",
  "95% intervals are equal-tailed and marginal. The 10 pairwise comparisons per parameter are exploratory.",
  "Posterior direction probabilities are not p-values or Bayes factors.",
  "lambda>0 can be imposed by the parameter bounds. Its interval excluding 0 is not a test of recency versus no recency.",
  "Likewise delta<1 can be imposed by the (0,1) parameterization. Check original Stan files for bounds across groups/models.",
  "Curves transform paired posterior draws before taking summaries. They describe transformed group locations.",
  "Reliability and prior curves describe isolated channel transformations, not the complete choice function.",
  "Reliability distortion is plotted over full 0-100% probability range as 100 * logistic(mu_alpha * logit(p) + mu_beta); only 50/55/65% were presented experimentally.",
  "Instruction power at trial t is delta^(t-1).",
  "No frequentist tests treat posterior draws as independent participants.",
  "Convergence screening includes available group, hierarchical and participant parameters, excluding constant columns.",
  "Missing sampler diagnostics require checking the original CSV files; a low Rhat alone is insufficient.",
  "LOO uses the chain-aware relative efficiency of likelihoods. No automatic moment matching is attempted.",
  "High Pareto k requires suitable refits, moment matching with a working model, or a different CV scheme before firm ranking.",
  "LOO estimates conditional held-out trial-choice prediction for these participants given the observed evidence/feedback.",
  "It does not measure prediction for new participants or future unseen sequences. Absolute ELPD is not compared across groups.",
  "Standard loo_compare SEs use observation-level contributions; within-participant dependence may affect their interpretation.",
  "Available participant IDs, trial order, choices and sample sequences are checked before comparison; known mismatches block comparison.",
  "Original trial IDs are not generally saved; matching uses participant ID, within-participant ordinal and full observed samples.",
  "If metadata is absent, equal-length comparisons are provisional and assume the same trials in the same saved order; this is not verified by equal lengths.",
  "Saved LOO objects are screened for observation count and available metadata. Without confirmed pointwise order, their comparisons are labelled provisional.",
  "Recomputed LOO caches are tied to each input fit's MD5 fingerprint.",
  "Results are conditional on the fitted files actually containing the model specification indicated by their filenames."
)
writeLines(
  notes,
  file.path(output_dir, "analysis_notes.txt")
)
capture.output(
  sessionInfo(),
  file = file.path(output_dir, "sessionInfo.txt")
)
cat(
  "\nAnalysis outputs: ",
  output_dir,
  "\n",
  sep = ""
)
print(writeup)
if (length(issues)) cat("\nReview tables/analysis_issues.csv before interpreting the results.\n")























# ============================================================================
# PAPER-READY STANDALONE MODELLING FIGURES
# Figure 4: LOO model comparison (four models, five groups)
# Figure 5A and 5B: independent reliability/recency plots
# Figure 6A, 6B and 6C: independent delta/alpha0/beta0 boxplots
# Supplements: close-up LOO, prior transformation, parameter estimates, contrasts
#
# Uses the SAME fitted model and parameter definitions as the original analysis.
# Does not refit Stan models or recompute the 20 LOO analyses.
# ============================================================================

# 1. PATHS AND PACKAGES ------------------------------------------------------
project_dir <- path.expand("~/Documents/GitHub/reliable_info_bias")
fits_dir <- file.path(project_dir, "stan/results/fits/exp11_unaware")
loo_dir <- file.path(project_dir, "stan/results/loo/exp11_unaware")
analysis_dir <- file.path(project_dir, "stan/results/four_model_analysis")
table_dir <- file.path(analysis_dir, "tables")
figure_dir <- file.path(analysis_dir, "paper_figures", "standalone")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

required <- c("ggplot2", "cmdstanr", "loo")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Missing required R packages: ", paste(missing, collapse = ", "))
}
suppressPackageStartupMessages({
  library(ggplot2)
  library(cmdstanr)
  library(loo)
})

# Set FALSE to recreate figures from the saved group-draw cache on later runs.
REBUILD_DRAW_CACHE <- FALSE
EXPORT_TIFF <- TRUE

# 2. EXACT MODEL AND GROUP NAMES ---------------------------------------------
group_files <- c(
  IU = "unaware_exp11",
  IA = "aware_exp11",
  EU = "aware_exp12",
  ET = "truthful_exp13",
  ED = "deceptive_exp13"
)
group_labels <- c(
  IU = "Implicit Unaware",
  IA = "Implicit Aware",
  EU = "Explicit Undirected",
  ET = "Explicit True",
  ED = "Explicit Deceptive"
)
# Retain the colour coding used in the original analysis.
group_cols <- c(
  IU = "#F4A3A3",
  IA = "#8FD694",
  EU = "#E69F00",
  ET = "#1B7837",
  ED = "#8B0000"
)
model_names <- c("simple", "learning", "learning_2channels",
                 "learning_2channel_instr")
model_labels <- c(
  simple = "Simple",
  learning = "Learning",
  learning_2channels = "Learning +\nprior weighting",
  learning_2channel_instr = "Learning + prior\nweighting + instruction"
)
# Fit filenames use learning_2channels; SAVED LOO filenames use 2channels.
loo_prefix <- c(
  simple = "simple",
  learning = "learning",
  learning_2channels = "2channels",
  learning_2channel_instr = "learning_2channel_instr"
)
main_prefix <- "learning_2channel_instr"
parameters <- c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta",
                "mu_alpha0", "mu_beta0")
reference_values <- c(mu_alpha=1, mu_beta=0, mu_lambda=0,
                      mu_delta=1, mu_alpha0=1, mu_beta0=0)

# 3. CONSISTENT PUBLICATION GRAPHICS ----------------------------------------
publication_theme <- function(base_size = 13.5) {
  theme_classic(base_size = base_size, base_family = "sans") +
    theme(
      plot.title = element_text(face = "bold", size = rel(1.08)),
      plot.tag = element_text(face = "bold", size = rel(1.22)),
      plot.margin = margin(8, 10, 8, 8),
      axis.title = element_text(size = rel(1.02), colour = "#101010"),
      axis.text = element_text(size = rel(0.95), colour = "#202020"),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = rel(1.00)),
      panel.spacing = grid::unit(.22, "in"),
      legend.title = element_blank(),
      legend.position = "none"
    )
}

save_fig <- function(plot, name, width, height) {
  base <- file.path(figure_dir, name)
  ggplot2::ggsave(paste0(base, ".pdf"), plot = plot,
                  width = width, height = height, units = "in", bg = "white")
  ggplot2::ggsave(paste0(base, ".png"), plot = plot,
                  width = width, height = height, units = "in", dpi = 400,
                  bg = "white")
  if (EXPORT_TIFF) {
    tryCatch(
      ggplot2::ggsave(paste0(base, ".tiff"), plot = plot,
                      width = width, height = height, units = "in", dpi = 600,
                      compression = "lzw", bg = "white"),
      error = function(e) message("TIFF unavailable for ", name, ": ",
                                  conditionMessage(e),
                                  "; PDF and PNG were saved.")
    )
  }
  message("Saved: ", name, " (.pdf, .png",
          if (EXPORT_TIFF) ", .tiff if supported" else "", ")")
}

# 4. FIGURE 4: LOO COMPARISON ------------------------------------------------
# Prefer the CSV created by the user's already-completed four-model analysis.
# If unavailable or incomplete, read the 20 small SAVED LOO objects, not the fits.
comparison_csv <- file.path(table_dir, "loo_comparisons_all_groups.csv")
comparison <- NULL
if (file.exists(comparison_csv)) {
  x <- tryCatch(read.csv(comparison_csv, stringsAsFactors = FALSE),
                error = function(e) NULL)
  needed <- c("group", "model", "elpd_diff", "se_diff")
  expected <- as.vector(outer(names(group_files), model_names, paste, sep="/"))
  if (!is.null(x) && all(needed %in% names(x)) &&
      nrow(x) == 20L &&
      setequal(paste(x$group, x$model, sep="/"), expected) &&
      all(is.finite(x$elpd_diff)) && all(is.finite(x$se_diff))) {
    comparison <- x
    message("Using the complete, previously computed LOO comparison CSV.")
  }
}

find_loo_objects <- function(x, depth = 0L) {
  if (inherits(x, "loo")) return(list(x))
  if (!is.list(x) || depth >= 5L) return(list())
  unlist(lapply(x, find_loo_objects, depth = depth + 1L), recursive = FALSE)
}

read_loo_rdata <- function(path) {
  if (!file.exists(path)) stop("Saved LOO file not found: ", path)
  env <- new.env(parent = globalenv())
  nms <- load(path, envir = env)
  objects <- find_loo_objects(mget(nms, envir = env, inherits = FALSE))
  if (length(objects) != 1L) {
    stop("Expected one LOO object in ", basename(path),
         "; found ", length(objects))
  }
  objects[[1L]]
}

if (is.null(comparison)) {
  message("No complete comparison CSV; reading the 20 saved LOO files.")
  chunks <- list()
  for (g in names(group_files)) {
    objs <- lapply(model_names, function(m) {
      name <- paste0(loo_prefix[[m]], "_", group_files[[g]], ".rdata")
      read_loo_rdata(file.path(loo_dir, name))
    })
    names(objs) <- model_names
    counts <- vapply(objs, function(x) nrow(x$pointwise), integer(1))
    if (length(unique(counts)) != 1L) {
      stop("LOO observation count mismatch in group ", g)
    }
    cmp <- as.data.frame(loo::loo_compare(objs))
    cmp$model <- rownames(cmp)
    cmp$group <- g
    chunks[[g]] <- cmp
  }
  comparison <- do.call(rbind, chunks)
  write.csv(comparison, file.path(figure_dir, "figure4_loo_data.csv"),
            row.names = FALSE)
}
comparison$group <- factor(as.character(comparison$group),
                           levels = names(group_files))
comparison$model <- factor(as.character(comparison$model), levels = model_names)

p4 <- ggplot(comparison, aes(x = model, y = elpd_diff, fill = group)) +
  geom_hline(yintercept = 0, linewidth = .45, linetype = "dashed") +
  geom_col(width = .78, colour = "#252525", linewidth = .25) +
  geom_errorbar(aes(ymin = elpd_diff - se_diff,
                    ymax = elpd_diff + se_diff),
                width = .17, linewidth = .4) +
  facet_wrap(~group, nrow = 1,
             labeller = labeller(group = as_labeller(group_labels))) +
  scale_x_discrete(labels = model_labels, drop = FALSE) +
  scale_fill_manual(values = group_cols, drop = FALSE) +
  labs(x = NULL, y = "ELPD difference from best model",
       title = "LOO model comparison") +
  publication_theme(13.5) +
  theme(axis.text.x = element_text(angle = 47, hjust = 1, vjust = 1,
                                   size = 11.2),
        axis.title.y = element_text(margin = margin(r = 8)))
save_fig(p4, "Figure_4_LOO_model_comparison", width = 16.5, height = 6.0)

# Optional: each Figure 4 group panel as a separate editable plot.
for (g in names(group_files)) {
  one_group <- comparison[as.character(comparison$group) == g, , drop = FALSE]
  p4_one <- ggplot(one_group, aes(x = model, y = elpd_diff)) +
    geom_hline(yintercept = 0, linetype = "dashed", linewidth = .45) +
    geom_col(fill = unname(group_cols[g]), width = .70,
             colour = "#252525", linewidth = .25) +
    geom_errorbar(aes(ymin = elpd_diff - se_diff,
                      ymax = elpd_diff + se_diff), width = .15, linewidth = .45) +
    scale_x_discrete(labels = model_labels, drop = FALSE) +
    labs(x = NULL, y = "ELPD difference from best model",
         title = unname(group_labels[g])) +
    publication_theme(13.2) +
    theme(axis.text.x = element_text(angle = 32, hjust = 1, size = 11.0))
  save_fig(p4_one, paste0("Figure_4_", g, "_LOO"), 7.2, 5.1)
}


# Supplemental close-up: helps interpret the near-tie between two-channel models.
zoom <- comparison[as.character(comparison$model) %in%
                     c("learning_2channels", "learning_2channel_instr"), ]
zoom$model <- factor(as.character(zoom$model),
                     levels = c("learning_2channels", "learning_2channel_instr"))
p_zoom <- ggplot(zoom, aes(x = model, y = elpd_diff, fill = group)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = .4) +
  geom_col(width = .65, colour = "#252525", linewidth = .25) +
  geom_errorbar(aes(ymin = elpd_diff - se_diff,
                    ymax = elpd_diff + se_diff), width = .15) +
  facet_wrap(~group, nrow = 1,
             labeller = labeller(group = as_labeller(group_labels))) +
  scale_x_discrete(labels = model_labels, drop = FALSE) +
  scale_fill_manual(values = group_cols) +
  labs(x = NULL, y = "ELPD difference from best model") +
  publication_theme(13.2) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10.8))
save_fig(p_zoom, "Supplement_LOO_two_prior_models", 14.5, 5.0)

# 5. LOAD ONLY FIVE MAIN-MODEL POSTERIORS -----------------------------------
fit_paths <- setNames(file.path(fits_dir,
                                paste0(main_prefix, "_", group_files, ".rdata")),
                      names(group_files))
if (!all(file.exists(fit_paths))) {
  stop("Missing instruction-model fits:\n",
       paste(fit_paths[!file.exists(fit_paths)], collapse = "\n"))
}

# Cache contains only 6 group parameters x posterior draws; it is small and
# is automatically invalidated if the original .rdata size/mtime changes.
file_info <- file.info(fit_paths)
manifest <- data.frame(file = normalizePath(fit_paths),
                       size = as.numeric(file_info$size),
                       mtime = as.numeric(file_info$mtime),
                       row.names = NULL)
draw_cache <- file.path(figure_dir, "main_model_group_posterior_draws.rds")
draws <- NULL
if (!REBUILD_DRAW_CACHE && file.exists(draw_cache)) {
  old <- tryCatch(readRDS(draw_cache), error = function(e) NULL)
  if (!is.null(old) && identical(old$manifest, manifest) &&
      identical(names(old$draws), names(group_files)) &&
      all(vapply(old$draws, function(x) all(parameters %in% names(x)),
                 logical(1)))) {
    draws <- old$draws
    message("Using cached main-model group posterior draws.")
  }
}

if (is.null(draws)) {
  draws <- list()
  for (g in names(group_files)) {
    message("Loading ", basename(fit_paths[[g]]), " (", g, ")")
    env <- new.env(parent = globalenv())
    nms <- load(fit_paths[[g]], envir = env)
    fits <- nms[vapply(nms, function(nm) inherits(env[[nm]], "CmdStanMCMC"),
                       logical(1))]
    if (length(fits) != 1L) {
      stop("Expected exactly one CmdStanMCMC in ", basename(fit_paths[[g]]),
           "; found ", length(fits))
    }
    fit <- env[[fits[[1L]]]]
    d <- as.data.frame(fit$draws(variables = parameters,
                                 format = "draws_matrix"))
    if (!all(parameters %in% names(d))) {
      stop("Missing group parameter(s) in ", basename(fit_paths[[g]]),
           ": ", paste(setdiff(parameters, names(d)), collapse = ", "))
    }
    d <- d[, parameters, drop = FALSE]
    if (!all(is.finite(as.matrix(d)))) stop("Non-finite parameter draws for ", g)
    draws[[g]] <- d
    rm(d, fit, env)
    invisible(gc())
  }
  saveRDS(list(manifest = manifest, draws = draws), draw_cache,
          compress = "xz")
}

posterior_summary <- do.call(rbind, lapply(names(draws), function(g) {
  do.call(rbind, lapply(parameters, function(par) {
    x <- draws[[g]][[par]]
    data.frame(group = g, parameter = par,
               mean = mean(x), median = median(x),
               lower = unname(quantile(x, .025)),
               upper = unname(quantile(x, .975)))
  }))
}))
rownames(posterior_summary) <- NULL
write.csv(posterior_summary, file.path(figure_dir, "figure_parameter_summary.csv"),
          row.names = FALSE)

# Guard against inadvertently drawing a different fit from the one used in the text.
old_summary_path <- file.path(table_dir, "main_model_parameter_summary.csv")
if (file.exists(old_summary_path)) {
  old_summ <- read.csv(old_summary_path, stringsAsFactors = FALSE)
  if (all(c("group", "parameter", "mean") %in% names(old_summ))) {
    a <- merge(posterior_summary, old_summ[, c("group", "parameter", "mean")],
               by = c("group", "parameter"), suffixes = c("_new", "_saved"))
    if (nrow(a) == 30L && any(abs(a$mean_new - a$mean_saved) > .02)) {
      warning("New posterior figures differ from main_model_parameter_summary.csv; ",
              "check whether the manuscript numbers use a different fit.")
    }
  }
}

summ <- function(x) {
  c(mean = mean(x), lower = unname(quantile(x, .025)),
    upper = unname(quantile(x, .975)))
}

# Calculate pointwise uncertainty using PAIRED alpha/beta posterior draws.
curve_data <- list()
rel_x <- sort(unique(c(seq(0, 100, by = .5), 50, 55, 65)))
for (g in names(draws)) {
  d <- draws[[g]]
  rel <- do.call(rbind, lapply(rel_x, function(x) {
    p <- pmin(pmax(x / 100, 1e-8), 1 - 1e-8)
    yy <- 100 * plogis(d$mu_alpha * qlogis(p) + d$mu_beta)
    if (x == 0) yy[] <- 0
    if (x == 100) yy[] <- 100
    data.frame(group = g, x = x, t(summ(yy)))
  }))
  seqw <- do.call(rbind, lapply(1:6, function(x) {
    data.frame(group = g, x = x,
               t(summ(exp(d$mu_lambda * (x - 6)))))
  }))
  prior <- do.call(rbind, lapply(seq(1, 99, by = 1), function(x) {
    yy <- 100 * plogis(d$mu_alpha0 * qlogis(x / 100) + d$mu_beta0)
    data.frame(group = g, x = x, t(summ(yy)))
  }))
  curve_data[[paste0(g, "_reliability")]] <- transform(rel, kind = "reliability")
  curve_data[[paste0(g, "_recency")]] <- transform(seqw, kind = "recency")
  curve_data[[paste0(g, "_prior")]] <- transform(prior, kind = "prior")
}
curves <- do.call(rbind, curve_data)
rownames(curves) <- NULL
curves$group <- factor(curves$group, levels = names(group_files))
write.csv(curves, file.path(figure_dir, "figure5_and_prior_curve_data.csv"),
          row.names = FALSE)

# 6. FIGURE 5: RELIABILITY DISTORTION + SEQUENTIAL WEIGHTING -----------------
rel <- curves[curves$kind == "reliability", ]
rel_points <- rel[rel$x %in% c(50, 55, 65), ]
seqw <- curves[curves$kind == "recency", ]

p5a <- ggplot(rel, aes(x = x, y = mean, colour = group, fill = group,
                       group = group)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              colour = "#4A4A4A", linewidth = .5) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10,
              colour = NA) +
  geom_line(linewidth = 1.05) +
  geom_errorbar(data = rel_points,
                aes(ymin = lower, ymax = upper), width = 1.0,
                linewidth = .5, show.legend = FALSE) +
  geom_point(data = rel_points, shape = 21, size = 2.4,
             stroke = .65, colour = "#252525", show.legend = FALSE) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(breaks = c(0, 25, 50, 75, 100), limits = c(0, 100),
                     expand = expansion(mult = 0)) +
  scale_y_continuous(breaks = c(0, 25, 50, 75, 100), limits = c(0, 100),
                     expand = expansion(mult = 0)) +
  coord_fixed(ratio = 1) +
  labs(tag = "A", title = "Reliability distortion",
       x = "Stated reliability (%)", y = "Distorted reliability (%)") +
  publication_theme(13.0) +
  theme(legend.position = "bottom",
        legend.text = element_text(size = 9),
        legend.key.width = grid::unit(.32, "in"),
        plot.tag.position = c(.02, .99)) +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))

p5b <- ggplot(seqw, aes(x = x, y = mean, colour = group, fill = group,
                        group = group)) +
  geom_hline(yintercept = 1, colour = "#4A4A4A", linetype = "dashed",
             linewidth = .5) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10,
              colour = NA) +
  geom_line(linewidth = 1.05) +
  geom_point(size = 2.0) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(breaks = 1:6, limits = c(1, 6),
                     expand = expansion(mult = .04)) +
  scale_y_continuous(limits = c(0, 1.05),
                     breaks = seq(0, 1, by = .2),
                     expand = expansion(mult = c(0, .01))) +
  labs(tag = "B", title = "Sequential weighting",
       x = "Sample position", y = "Weight relative to sample 6") +
  publication_theme(13.0) +
  theme(legend.position = "bottom",
        legend.text = element_text(size = 9),
        legend.key.width = grid::unit(.32, "in"),
        plot.tag.position = c(.02, .99)) +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))

# Separate publication-ready figures; no panel-combining dependency.
save_fig(p5a, "Figure_5A_reliability_distortion", 7.4, 6.5)
save_fig(p5b, "Figure_5B_sequential_weighting", 7.4, 6.0)

# 7. FIGURE 6: THREE INDEPENDENT GROUP-LEVEL POSTERIOR BOXPLOTS ------------
# The manuscript legends describe each panel independently. Each file therefore
# contains exactly one parameter; the boxes summarise posterior uncertainty
# in the GROUP-level parameter, not participant-level heterogeneity.
# ggplot2 boxplots: median / quartiles / 1.5 x IQR whiskers.

make_parameter_boxplot <- function(parameter, panel_tag, title) {
  data <- do.call(rbind, lapply(names(draws), function(g) {
    data.frame(group = g, value = draws[[g]][[parameter]])
  }))
  data$group <- factor(data$group, levels = names(group_files))
  benchmark <- unname(reference_values[[parameter]])
  
  ggplot(data, aes(x = group, y = value, fill = group)) +
    geom_hline(yintercept = benchmark, colour = "#454545",
               linetype = "dashed", linewidth = .55) +
    geom_boxplot(width = .62, alpha = .88, outlier.shape = NA,
                 colour = "#303030", linewidth = .46,
                 coef = 1.5) +
    scale_fill_manual(values = group_cols, labels = group_labels,
                      drop = FALSE) +
    labs(tag = panel_tag, title = title,
         x = "Experimental group", y = "Group-level posterior parameter") +
    publication_theme(13.5) +
    theme(legend.position = "bottom",
          legend.text = element_text(size = 11),
          axis.text.x = element_text(size = 11.5),
          plot.tag.position = c(.02, .99),
          plot.title = element_text(margin = margin(b = 8))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))
}

p6a <- make_parameter_boxplot("mu_delta", "A",
                              expression("Belief updating (" * delta * ")"))
p6b <- make_parameter_boxplot("mu_alpha0", "B",
                              expression("Prior sensitivity (" * alpha[0] * ")"))
p6c <- make_parameter_boxplot("mu_beta0", "C",
                              expression("Prior bias (" * beta[0] * ")"))
save_fig(p6a, "Figure_6A_belief_updating_delta", 7.3, 5.7)
save_fig(p6b, "Figure_6B_prior_sensitivity_alpha0", 7.3, 5.7)
save_fig(p6c, "Figure_6C_prior_bias_beta0", 7.3, 5.7)

# Separate parameter plots for the three parameters entering Figure 5.
# These are supplementary analyses; Figure 5 itself shows their modelled effects.
save_fig(make_parameter_boxplot("mu_alpha", "",
                                expression("Reliability sensitivity (" * alpha * ")")),
         "Supplement_alpha_posterior_boxplot", 7.3, 5.7)
save_fig(make_parameter_boxplot("mu_beta", "",
                                expression("Reliability bias (" * beta * ")")),
         "Supplement_beta_posterior_boxplot", 7.3, 5.7)
save_fig(make_parameter_boxplot("mu_lambda", "",
                                expression("Recency (" * lambda * ")")),
         "Supplement_lambda_posterior_boxplot", 7.3, 5.7)

# 8. OPTIONAL SUPPLEMENTARY FIGURES -----------------------------------------
# Prior curve: an isolated log-odds transformation, NOT the full choice model.
prior <- curves[curves$kind == "prior", ]
p_prior <- ggplot(prior, aes(x = x, y = mean, colour = group, fill = group,
                             group = group)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "#444444") +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10, colour = NA) +
  geom_line(linewidth = 1.05) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25)) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 25)) +
  coord_fixed() +
  labs(x = "Learned prior P(Blue) (%)",
       y = "Transformed prior channel (%)") +
  publication_theme(13.0) +
  theme(legend.position = "bottom") +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_prior, "Supplement_prior_channel_transformation", 7.2, 6.6)

# Posterior group estimates and 95% CrI for all six parameters.
labels_all <- c(mu_alpha="alpha", mu_beta="beta", mu_lambda="lambda",
                mu_delta="delta", mu_alpha0="alpha[0]", mu_beta0="beta[0]")
all_summary <- posterior_summary
all_summary$group <- factor(all_summary$group, levels = names(group_files))
all_summary$parameter <- factor(all_summary$parameter, levels = parameters)
all_refs <- data.frame(parameter = factor(parameters, levels = parameters),
                       reference = unname(reference_values[parameters]))
p_all <- ggplot(all_summary, aes(x = group, y = mean, colour = group)) +
  geom_hline(data = all_refs, aes(yintercept = reference),
             inherit.aes = FALSE, linetype = "dashed", colour = "#555555") +
  geom_linerange(aes(ymin = lower, ymax = upper), linewidth = .75) +
  geom_point(size = 2.5) +
  facet_wrap(~parameter, scales = "free_y", ncol = 3,
             labeller = labeller(parameter = as_labeller(labels_all, label_parsed))) +
  scale_colour_manual(values = group_cols) +
  labs(x = "Experimental group", y = "Posterior mean and 95% CrI") +
  publication_theme(13.0)
save_fig(p_all, "Supplement_all_six_parameter_intervals", 11.5, 7.2)

contrast_csv <- file.path(table_dir, "main_pairwise_statistics_full.csv")
if (file.exists(contrast_csv)) {
  contrasts <- read.csv(contrast_csv, stringsAsFactors = FALSE)
  if (all(c("parameter", "group1", "group2", "mean", "lower", "upper",
            "CrI_excludes_zero") %in% names(contrasts))) {
    significant <- contrasts[contrasts$CrI_excludes_zero %in% TRUE, ]
    if (nrow(significant)) {
      significant$contrast <- paste(significant$group1,
                                    significant$group2, sep = " - ")
      significant$parameter <- factor(significant$parameter,
                                      levels = parameters)
      p_contrasts <- ggplot(significant,
                            aes(x = mean, y = contrast)) +
        geom_vline(xintercept = 0, linetype = "dashed", colour = "#555555") +
        geom_segment(aes(x = lower, xend = upper, yend = contrast),
                     linewidth = .75, colour = "#333333") +
        geom_point(size = 2.35, colour = "#1C4F7D") +
        facet_wrap(~parameter, scales = "free_x", ncol = 3,
                   labeller = labeller(parameter = as_labeller(labels_all,
                                                               label_parsed))) +
        labs(x = "Group contrast (posterior mean and 95% CrI)",
             y = "Group 1 minus group 2") +
        publication_theme(13.0)
      save_fig(p_contrasts, "Supplement_credible_group_contrasts", 11.3, 6.1)
    }
  }
}

# 9. CAPTION AND INTERPRETATION NOTES ---------------------------------------
caption_notes <- c(
  "Figure 4. Leave-one-out model comparison across five experimental groups.",
  "Bars indicate ELPD differences relative to the best-fitting model within each group; error bars are one standard error. Higher ELPD indicates better predictive performance.",
  "The four models are Simple, Learning, Learning + Prior Weighting, and Learning + Prior Weighting + Instruction.",
  "NOTE: Original saved LOO pointwise observation ordering remains to be independently verified before the comparison is treated as final.",
  "",
  "Figure 5. Reliability distortion and sequential weighting.",
  "(A) Distorted reliability as a function of stated reliability, derived from paired group-level posterior draws of alpha and beta. Dashed line: normative identity transformation.",
  "Markers identify the experimentally presented 50%, 55%, and 65% sources. Ribbons and marker error bars: pointwise 95% credible intervals.",
  "The full 0-100% curve is an extrapolation outside the experimental source levels.",
  "(B) Sequential weighting derived from group-level lambda posterior draws: exp(lambda*(position-6)); the sixth sample has relative weight 1.",
  "Ribbons indicate pointwise 95% credible intervals. Dashed horizontal line: equal weighting across samples.",
  "Lambda was constrained positive, so its fitted sign does not independently establish recency over equal weighting.",
  "",
  "Figure 6. Belief updating and prior-belief weighting (three separate plot files).",
  "(A) Delta: feedback retention; dashed reference = 1, no discounting of accumulated feedback.",
  "(B) Alpha0: prior sensitivity; dashed reference = 1, unchanged learned prior log-odds.",
  "(C) Beta0: prior bias; dashed reference = 0, no additional baseline colour bias.",
  "Boxplots show posterior distributions of group-level parameter estimates (NOT participant-specific distributions). Boxes: median/IQR; whiskers: 1.5 x IQR.",
  "Delta was bounded above by 1 in these fitted models; comparing its interval with that boundary alone does not demonstrate optimal/suboptimal learning.",
  "",
  "Supplement prior-channel transformation: logit^(-1)(alpha0*logit(p)+beta0); this is an isolated channel transformation, not the complete choice probability.",
  "Abbreviations: IU = Implicit Unaware, IA = Implicit Aware, EU = Explicit Undirected, ET = Explicit True, ED = Explicit Deceptive."
)
writeLines(caption_notes, file.path(figure_dir, "figure_captions_and_notes.txt"))
message("\nAll standalone publication figures saved to:\n", figure_dir,
        "\nInspect the PDF versions before submission.")
















rm(list = ls(all.names = TRUE))

# ============================================================================
# PAPER-READY STANDALONE MODELLING FIGURES
# FIGURE 4: Four-model LOO comparison across five experimental groups.
# FIGURE 5: Reliability distortion and sequential weighting (lambda), side by side.
# FIGURE 6: Belief updating (delta) and the two prior-weighting parameters.
# Additional original plots are retained as individual and supplementary PNGs:
# LOO group panels/close-up; reliability/position curves; individual boxplots;
# parameter densities/histograms, six-parameter intervals and boxplots;
# prior-channel curve and credible between-group posterior contrasts.
#
# NO posterior predictive checks. NO PDFs, TIFFs, CSVs or new RDS files.
# No model refits and no synthetic or invented results. Existing fitted files are read.
# ============================================================================

# 1. PATHS AND PACKAGES ------------------------------------------------------
project_dir <- path.expand("~/Documents/GitHub/reliable_info_bias")
fits_dir <- file.path(project_dir, "stan/results/fits/exp11_unaware")
loo_dir <- file.path(project_dir, "stan/results/loo/exp11_unaware")
analysis_dir <- file.path(project_dir, "stan/results/four_model_analysis")
table_dir <- file.path(analysis_dir, "tables")
figure_dir <- file.path(analysis_dir, "paper_figures", "manuscript_png_only")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

required <- c("ggplot2", "cmdstanr", "loo", "patchwork", "gridExtra")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Missing required R packages: ", paste(missing, collapse = ", "))
}
suppressPackageStartupMessages({
  library(ggplot2)
  library(cmdstanr)
  library(loo)
  library(patchwork)
  library(gridExtra)
})

# If an existing valid group-draw cache is present, it may be read.
# This plotting script does not write or update any caches.
USE_EXISTING_DRAW_CACHE <- TRUE
SHOW_PLOTS <- FALSE  # Set TRUE to preview each figure in RStudio
PNG_DPI <- 400

# 2. EXACT MODEL AND GROUP NAMES ---------------------------------------------
group_files <- c(
  IU = "unaware_exp11",
  IA = "aware_exp11",
  EU = "aware_exp12",
  ET = "truthful_exp13",
  ED = "deceptive_exp13"
)
group_labels <- c(
  IU = "Implicit Unaware",
  IA = "Implicit Aware",
  EU = "Explicit Undirected",
  ET = "Explicit True",
  ED = "Explicit Deceptive"
)
# Retain the colour coding used in the original analysis.
group_cols <- c(
  IU = "#F4A3A3",
  IA = "#8FD694",
  EU = "#E69F00",
  ET = "#1B7837",
  ED = "#8B0000"
)
model_names <- c("simple", "learning", "learning_2channels",
                 "learning_2channel_instr")
model_labels <- c(
  simple = "Basic",
  learning = "Learning",
  learning_2channels = "L & PW",
  learning_2channel_instr = "L & PW & PI"
)
# Fit filenames use learning_2channels; SAVED LOO filenames use 2channels.
loo_prefix <- c(
  simple = "simple",
  learning = "learning",
  learning_2channels = "2channels",
  learning_2channel_instr = "learning_2channel_instr"
)
main_prefix <- "learning_2channel_instr"
parameters <- c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta",
                "mu_alpha0", "mu_beta0")
reference_values <- c(mu_alpha=1, mu_beta=0, mu_lambda=0,
                      mu_delta=1, mu_alpha0=1, mu_beta0=0)

# 3. CONSISTENT PUBLICATION GRAPHICS ----------------------------------------
publication_theme <- function(base_size = 18.0) {
  theme_classic(base_size = base_size, base_family = "sans") +
    theme(
      plot.title = element_text(face = "bold", size = base_size + 1.5),
      plot.tag = element_text(face = "bold", size = base_size + 3.5),
      plot.margin = margin(12, 14, 12, 12),
      axis.title = element_text(size = base_size + 3, colour = "#171717"),
      axis.text = element_text(size = base_size + 1.0, colour = "#292929"),
      axis.line = element_line(colour = "#303030", linewidth = .45),
      axis.ticks = element_line(linewidth = .4),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", size = base_size + .6),
      panel.spacing = grid::unit(.3, "in"),
      legend.title = element_blank(),
      legend.text = element_text(size = base_size - .2),
      legend.position = "none"
    )
}

save_fig <- function(plot, name, width, height) {
  # One PNG per requested figure. Existing files with the same name are replaced.
  ggplot2::ggsave(file.path(figure_dir, paste0(name, ".png")), plot = plot,
                  width = width, height = height, units = "in",
                  dpi = PNG_DPI, bg = "white", limitsize = FALSE)
  if (SHOW_PLOTS) print(plot)
  message("Saved PNG: ", name)
}

extract_legend_grob <- function(plot) {
  g <- ggplotGrob(plot)
  idx <- which(vapply(g$grobs, function(x) x$name, character(1)) == "guide-box")
  if (!length(idx)) return(NULL)
  g$grobs[[idx[1]]]
}

save_arranged_grob <- function(grob_obj, name, width, height) {
  ggplot2::ggsave(file.path(figure_dir, paste0(name, ".png")), plot = grob_obj,
                  width = width, height = height, units = "in",
                  dpi = PNG_DPI, bg = "white", limitsize = FALSE)
  message("Saved PNG: ", name)
}

# 4. FIGURE 4: LOO COMPARISON ------------------------------------------------
# Compare ELPD only within each group; do not compare absolute ELPD across groups.
# Saved LOO pointwise ordering must match between models within each group.

# Prefer the CSV created by the user's already-completed four-model analysis.
# If unavailable or incomplete, read the 20 small SAVED LOO objects, not the fits.
comparison_csv <- file.path(table_dir, "loo_comparisons_all_groups.csv")
comparison <- NULL
if (file.exists(comparison_csv)) {
  x <- tryCatch(read.csv(comparison_csv, stringsAsFactors = FALSE),
                error = function(e) NULL)
  needed <- c("group", "model", "elpd_diff", "se_diff")
  expected <- as.vector(outer(names(group_files), model_names, paste, sep="/"))
  if (!is.null(x) && all(needed %in% names(x)) &&
      nrow(x) == 20L &&
      setequal(paste(x$group, x$model, sep="/"), expected) &&
      all(is.finite(x$elpd_diff)) && all(is.finite(x$se_diff))) {
    comparison <- x
    message("Using the complete, previously computed LOO comparison CSV.")
  }
}

find_loo_objects <- function(x, depth = 0L) {
  if (inherits(x, "loo")) return(list(x))
  if (!is.list(x) || depth >= 5L) return(list())
  unlist(lapply(x, find_loo_objects, depth = depth + 1L), recursive = FALSE)
}

read_loo_rdata <- function(path) {
  if (!file.exists(path)) stop("Saved LOO file not found: ", path)
  env <- new.env(parent = globalenv())
  nms <- load(path, envir = env)
  objects <- find_loo_objects(mget(nms, envir = env, inherits = FALSE))
  if (length(objects) != 1L) {
    stop("Expected one LOO object in ", basename(path),
         "; found ", length(objects))
  }
  objects[[1L]]
}

if (is.null(comparison)) {
  message("No complete comparison CSV; reading the 20 saved LOO files.")
  chunks <- list()
  for (g in names(group_files)) {
    objs <- lapply(model_names, function(m) {
      name <- paste0(loo_prefix[[m]], "_", group_files[[g]], ".rdata")
      read_loo_rdata(file.path(loo_dir, name))
    })
    names(objs) <- model_names
    counts <- vapply(objs, function(x) nrow(x$pointwise), integer(1))
    if (length(unique(counts)) != 1L) {
      stop("LOO observation count mismatch in group ", g)
    }
    cmp <- as.data.frame(loo::loo_compare(objs))
    cmp$model <- rownames(cmp)
    cmp$group <- g
    chunks[[g]] <- cmp
  }
  comparison <- do.call(rbind, chunks)
}
comparison$group <- factor(as.character(comparison$group),
                           levels = names(group_files))
comparison$model <- factor(as.character(comparison$model), levels = model_names)

p4 <- ggplot(comparison, aes(x = model, y = elpd_diff, fill = group)) +
  geom_hline(yintercept = 0, linewidth = .45, linetype = "dashed") +
  geom_col(width = .78, colour = "#252525", linewidth = .25) +
  geom_errorbar(aes(ymin = elpd_diff - se_diff,
                    ymax = elpd_diff + se_diff),
                width = .17, linewidth = .4) +
  facet_wrap(~group, nrow = 1,
             labeller = labeller(group = as_labeller(group_labels))) +
  scale_x_discrete(labels = model_labels, drop = FALSE) +
  scale_fill_manual(values = group_cols, drop = FALSE) +
  labs(x = NULL, y = "ELPD difference from best model",
       title = "LOO model comparison") +
  publication_theme(16.2) +
  theme(axis.text.x = element_text(angle = 47, hjust = 1, vjust = 1,
                                   size = 13.2),
        axis.title.y = element_text(margin = margin(r = 8)))
save_fig(p4, "Figure_4_LOO_model_comparison", width = 19.0, height = 7.3)

# Optional: each Figure 4 group panel as a separate editable plot.
for (g in names(group_files)) {
  one_group <- comparison[as.character(comparison$group) == g, , drop = FALSE]
  p4_one <- ggplot(one_group, aes(x = model, y = elpd_diff)) +
    geom_hline(yintercept = 0, linetype = "dashed", linewidth = .45) +
    geom_col(fill = unname(group_cols[g]), width = .70,
             colour = "#252525", linewidth = .25) +
    geom_errorbar(aes(ymin = elpd_diff - se_diff,
                      ymax = elpd_diff + se_diff), width = .15, linewidth = .45) +
    scale_x_discrete(labels = model_labels, drop = FALSE) +
    labs(x = NULL, y = "ELPD difference from best model",
         title = unname(group_labels[g])) +
    publication_theme(16.0) +
    theme(axis.text.x = element_text(angle = 32, hjust = 1, size = 13.0))
  save_fig(p4_one, paste0("Figure_4_", g, "_LOO"), 7.2, 5.1)
}


# Supplemental close-up: helps interpret the near-tie between two-channel models.
zoom <- comparison[as.character(comparison$model) %in%
                     c("learning_2channels", "learning_2channel_instr"), ]
zoom$model <- factor(as.character(zoom$model),
                     levels = c("learning_2channels", "learning_2channel_instr"))
p_zoom <- ggplot(zoom, aes(x = model, y = elpd_diff, fill = group)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = .4) +
  geom_col(width = .65, colour = "#252525", linewidth = .25) +
  geom_errorbar(aes(ymin = elpd_diff - se_diff,
                    ymax = elpd_diff + se_diff), width = .15) +
  facet_wrap(~group, nrow = 1,
             labeller = labeller(group = as_labeller(group_labels))) +
  scale_x_discrete(labels = model_labels, drop = FALSE) +
  scale_fill_manual(values = group_cols) +
  labs(x = NULL, y = "ELPD difference from best model") +
  publication_theme(15.0) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 12.8))
save_fig(p_zoom, "Supplement_LOO_two_prior_models", 16.5, 6.2)

# 5. LOAD ONLY FIVE MAIN-MODEL POSTERIORS -----------------------------------
fit_paths <- setNames(file.path(fits_dir,
                                paste0(main_prefix, "_", group_files, ".rdata")),
                      names(group_files))
if (!all(file.exists(fit_paths))) {
  stop("Missing instruction-model fits:\n",
       paste(fit_paths[!file.exists(fit_paths)], collapse = "\n"))
}

# A pre-existing cache may accelerate plotting if its manifest exactly matches
# the five currently selected fits. This script never creates a cache.
file_info <- file.info(fit_paths)
manifest <- data.frame(file = normalizePath(fit_paths),
                       size = as.numeric(file_info$size),
                       mtime = as.numeric(file_info$mtime),
                       row.names = NULL)
draw_cache <- file.path(figure_dir, "main_model_group_posterior_draws.rds")
draws <- NULL
if (USE_EXISTING_DRAW_CACHE && file.exists(draw_cache)) {
  old <- tryCatch(readRDS(draw_cache), error = function(e) NULL)
  if (!is.null(old) && identical(old$manifest, manifest) &&
      identical(names(old$draws), names(group_files)) &&
      all(vapply(old$draws, function(x) all(parameters %in% names(x)),
                 logical(1)))) {
    draws <- old$draws
    message("Using cached main-model group posterior draws.")
  }
}

if (is.null(draws)) {
  draws <- list()
  for (g in names(group_files)) {
    message("Loading ", basename(fit_paths[[g]]), " (", g, ")")
    env <- new.env(parent = globalenv())
    nms <- load(fit_paths[[g]], envir = env)
    fits <- nms[vapply(nms, function(nm) inherits(env[[nm]], "CmdStanMCMC"),
                       logical(1))]
    if (length(fits) != 1L) {
      stop("Expected exactly one CmdStanMCMC in ", basename(fit_paths[[g]]),
           "; found ", length(fits))
    }
    fit <- env[[fits[[1L]]]]
    d <- as.data.frame(fit$draws(variables = parameters,
                                 format = "draws_matrix"))
    if (!all(parameters %in% names(d))) {
      stop("Missing group parameter(s) in ", basename(fit_paths[[g]]),
           ": ", paste(setdiff(parameters, names(d)), collapse = ", "))
    }
    d <- d[, parameters, drop = FALSE]
    if (!all(is.finite(as.matrix(d)))) stop("Non-finite parameter draws for ", g)
    draws[[g]] <- d
    rm(d, fit, env)
    invisible(gc())
  }
}

posterior_summary <- do.call(rbind, lapply(names(draws), function(g) {
  do.call(rbind, lapply(parameters, function(par) {
    x <- draws[[g]][[par]]
    data.frame(group = g, parameter = par,
               mean = mean(x), median = median(x),
               lower = unname(quantile(x, .025)),
               upper = unname(quantile(x, .975)))
  }))
}))
rownames(posterior_summary) <- NULL

# Guard against inadvertently drawing a different fit from the one used in the text.
old_summary_path <- file.path(table_dir, "main_model_parameter_summary.csv")
if (file.exists(old_summary_path)) {
  old_summ <- read.csv(old_summary_path, stringsAsFactors = FALSE)
  if (all(c("group", "parameter", "mean") %in% names(old_summ))) {
    a <- merge(posterior_summary, old_summ[, c("group", "parameter", "mean")],
               by = c("group", "parameter"), suffixes = c("_new", "_saved"))
    if (nrow(a) == 30L && any(abs(a$mean_new - a$mean_saved) > .02)) {
      warning("New posterior figures differ from main_model_parameter_summary.csv; ",
              "check whether the manuscript numbers use a different fit.")
    }
  }
}

summ <- function(x) {
  c(mean = mean(x), lower = unname(quantile(x, .025)),
    upper = unname(quantile(x, .975)))
}

# Calculate pointwise uncertainty using PAIRED alpha/beta posterior draws.
curve_data <- list()
rel_x <- sort(unique(c(seq(0, 100, by = .5), 50, 55, 65)))
for (g in names(draws)) {
  d <- draws[[g]]
  rel <- do.call(rbind, lapply(rel_x, function(x) {
    p <- pmin(pmax(x / 100, 1e-8), 1 - 1e-8)
    yy <- 100 * plogis(d$mu_alpha * qlogis(p) + d$mu_beta)
    if (x == 0) yy[] <- 0
    if (x == 100) yy[] <- 100
    data.frame(group = g, x = x, t(summ(yy)))
  }))
  seqw <- do.call(rbind, lapply(1:6, function(x) {
    data.frame(group = g, x = x,
               t(summ(exp(d$mu_lambda * (x - 6)))))
  }))
  prior <- do.call(rbind, lapply(seq(1, 99, by = 1), function(x) {
    yy <- 100 * plogis(d$mu_alpha0 * qlogis(x / 100) + d$mu_beta0)
    data.frame(group = g, x = x, t(summ(yy)))
  }))
  curve_data[[paste0(g, "_reliability")]] <- transform(rel, kind = "reliability")
  curve_data[[paste0(g, "_recency")]] <- transform(seqw, kind = "recency")
  curve_data[[paste0(g, "_prior")]] <- transform(prior, kind = "prior")
}
curves <- do.call(rbind, curve_data)
rownames(curves) <- NULL
curves$group <- factor(curves$group, levels = names(group_files))

# 6. FIGURE 5: RELIABILITY DISTORTION + SEQUENTIAL WEIGHTING -----------------
rel <- curves[curves$kind == "reliability", ]
rel_points <- rel[rel$x %in% c(50, 55, 65), ]
seqw <- curves[curves$kind == "recency", ]

p5a <- ggplot(rel, aes(x = x, y = mean, colour = group, fill = group,
                       group = group)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              colour = "#4A4A4A", linewidth = .5) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10,
              colour = NA) +
  geom_line(linewidth = 1.05) +
  geom_errorbar(data = rel_points,
                aes(ymin = lower, ymax = upper), width = 1.0,
                linewidth = .5, show.legend = FALSE) +
  geom_point(data = rel_points, shape = 21, size = 2.4,
             stroke = .65, colour = "#252525", show.legend = FALSE) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(breaks = c(0, 25, 50, 75, 100), limits = c(0, 100),
                     expand = expansion(mult = 0)) +
  scale_y_continuous(breaks = c(0, 25, 50, 75, 100), limits = c(0, 100),
                     expand = expansion(mult = 0)) +
  coord_fixed(ratio = 1) +
  labs(tag = "A", title = "Reliability distortion",
       x = "Stated reliability (%)", y = "Distorted reliability (%)") +
  publication_theme(16.0) +
  theme(legend.position = "bottom",
        legend.text = element_text(size = 13.5),
        legend.key.width = grid::unit(.36, "in"),
        plot.tag.position = c(.02, .99)) +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))

p5b <- ggplot(seqw, aes(x = x, y = mean, colour = group, fill = group,
                        group = group)) +
  geom_hline(yintercept = 1, colour = "#4A4A4A", linetype = "dashed",
             linewidth = .5) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10,
              colour = NA) +
  geom_line(linewidth = 1.05) +
  geom_point(size = 2.0) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(breaks = 1:6, limits = c(1, 6),
                     expand = expansion(mult = .04)) +
  scale_y_continuous(limits = c(0, 1.05),
                     breaks = seq(0, 1, by = .2),
                     expand = expansion(mult = c(0, .01))) +
  labs(tag = "B", title = expression("Sequential weighting (" * lambda * ")"),
       x = "Sample position", y = "Weight relative to sample 6") +
  publication_theme(16.0) +
  theme(legend.position = "none",
        plot.tag.position = c(.02, .99))

# Main manuscript figure: one two-panel PNG, with one shared legend only.
p5a_for_legend <- p5a + theme(legend.position = "bottom")
p5_legend <- extract_legend_grob(p5a_for_legend)
p5a_noleg <- p5a + theme(legend.position = "none")
p5b_noleg <- p5b + theme(legend.position = "none")
p5_panels <- p5a_noleg | p5b_noleg
p5_combined <- gridExtra::arrangeGrob(
  p5_panels,
  p5_legend,
  ncol = 1,
  heights = c(11.5, 1.8)
)
save_arranged_grob(p5_combined, "Figure_5_reliability_distortion_and_sequential_weighting", 17.2, 8.5)

# Preserve the individual curves from the original script as PNGs too.
save_fig(p5a, "Figure_5A_reliability_distortion", 8.5, 7.0)
save_fig(p5b, "Figure_5B_sequential_weighting", 8.5, 7.0)

# 7. FIGURE 6: BELIEF UPDATING, ALPHA0 AND BETA0 IN ONE THREE-PANEL FIGURE ----------
# Boxplots summarise posterior uncertainty
# in the GROUP-level parameter, not participant-level heterogeneity.
# ggplot2 boxplots: median / quartiles / 1.5 x IQR whiskers.

make_parameter_boxplot <- function(parameter, panel_tag, title) {
  data <- do.call(rbind, lapply(names(draws), function(g) {
    data.frame(group = g, value = draws[[g]][[parameter]])
  }))
  data$group <- factor(data$group, levels = names(group_files))
  benchmark <- unname(reference_values[[parameter]])
  
  ggplot(data, aes(x = group, y = value, fill = group)) +
    geom_hline(yintercept = benchmark, colour = "#454545",
               linetype = "dashed", linewidth = .55) +
    geom_boxplot(width = .62, alpha = .88, outlier.shape = NA,
                 colour = "#303030", linewidth = .46,
                 coef = 1.5) +
    scale_fill_manual(values = group_cols, labels = group_labels,
                      drop = FALSE) +
    labs(tag = panel_tag, title = title,
         x = "Experimental group", y = "Group-level posterior parameter") +
    publication_theme(15.0) +
    theme(legend.position = "bottom",
          legend.text = element_text(size = 11),
          axis.text.x = element_text(size = 13.2),
          plot.tag.position = c(.02, .99),
          plot.title = element_text(margin = margin(b = 8))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))
}

p6a <- make_parameter_boxplot("mu_delta", "A",
                              expression("Belief updating (" * delta * ")"))
p6b <- make_parameter_boxplot("mu_alpha0", "B",
                              expression("Prior weighting (" * alpha[0] * ")"))
p6c <- make_parameter_boxplot("mu_beta0", "C",
                              expression("Prior weighting (" * beta[0] * ")"))
# Three-panel manuscript figure; both prior panels use the same descriptor.
p6 <- (p6a | p6b | p6c) + patchwork::plot_layout(guides = "collect") &
  theme(legend.position = "bottom", legend.text = element_text(size = 12))
save_fig(p6, "Figure_6_belief_updating_and_prior_weighting", 18.8, 7.8)

# Also retain the three individual plots from the supplied script.
save_fig(p6a, "Figure_6A_belief_updating_delta", 8.4, 6.5)
save_fig(p6b, "Figure_6B_prior_weighting_alpha0", 8.2, 6.3)
save_fig(p6c, "Figure_6C_prior_weighting_beta0", 8.2, 6.3)

# Separate parameter plots for the three parameters entering Figure 5.
# These are supplementary analyses; Figure 5 itself shows their modelled effects.
save_fig(make_parameter_boxplot("mu_alpha", "",
                                expression("Reliability distortion (" * alpha * ")")),
         "Supplement_reliability_distortion_alpha_boxplot", 7.3, 5.7)
save_fig(make_parameter_boxplot("mu_beta", "",
                                expression("Reliability distortion (" * beta * ")")),
         "Supplement_reliability_distortion_beta_boxplot", 7.3, 5.7)
save_fig(make_parameter_boxplot("mu_lambda", "",
                                expression("Recency (" * lambda * ")")),
         "Supplement_lambda_posterior_boxplot", 7.3, 5.7)

# 8. COMPLETE ORIGINAL PARAMETER-PLOT SET -----------------------------------
# These are group-level posterior draws from the six-parameter instruction model,
# NOT posterior predictive checks or participant-level distributions.

parameter_plot_labels <- c(
  mu_alpha = "Reliability~distortion~(alpha)",
  mu_beta = "Reliability~distortion~(beta)",
  mu_lambda = "Sequential~weighting~(lambda)",
  mu_delta = "Belief~updating~(delta)",
  mu_alpha0 = "Prior~weighting~(alpha[0])",
  mu_beta0 = "Prior~weighting~(beta[0])"
)

all_draws_long <- do.call(rbind, lapply(names(draws), function(g) {
  do.call(rbind, lapply(parameters, function(par) {
    data.frame(group = g, parameter = par,
               value = draws[[g]][[par]])
  }))
}))
all_draws_long$group <- factor(all_draws_long$group, levels = names(group_files))
all_draws_long$parameter <- factor(all_draws_long$parameter, levels = parameters)

reference_df <- data.frame(
  parameter = factor(parameters, levels = parameters),
  reference = unname(reference_values[parameters])
)

# All six posterior distributions: the original histogram plot, reorganised
# as two rows to avoid tiny labels in a seven-across layout.
p_all_distributions <- ggplot(all_draws_long,
                              aes(x = value, fill = group, colour = group)) +
  geom_histogram(aes(y = after_stat(density)), bins = 55,
                 position = "identity", alpha = .18, linewidth = .2) +
  geom_vline(data = reference_df, aes(xintercept = reference),
             inherit.aes = FALSE, colour = "#555555", linetype = "dashed") +
  facet_wrap(~parameter, ncol = 3, scales = "free",
             labeller = labeller(parameter =
                                   as_labeller(parameter_plot_labels, label_parsed))) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  labs(x = "Group-level posterior parameter", y = "Posterior density") +
  publication_theme(15) +
  theme(legend.position = "bottom", legend.text = element_text(size = 12)) +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_all_distributions, "Supplement_all_six_posterior_distributions", 16, 10)

# Four overlapping posterior density curves: alpha, beta, alpha0, beta0.
four_params <- c("mu_alpha", "mu_beta", "mu_alpha0", "mu_beta0")
four_draws <- all_draws_long[as.character(all_draws_long$parameter) %in% four_params, ]
four_draws$parameter <- factor(as.character(four_draws$parameter), levels = four_params)
four_refs <- reference_df[as.character(reference_df$parameter) %in% four_params, ]
p_four_densities <- ggplot(four_draws,
                           aes(x = value, colour = group, fill = group)) +
  geom_density(alpha = .12, linewidth = .95, trim = TRUE) +
  geom_vline(data = four_refs, aes(xintercept = reference),
             inherit.aes = FALSE, colour = "#555555", linetype = "dashed") +
  facet_wrap(~parameter, nrow = 1, scales = "free_x",
             labeller = labeller(parameter =
                                   as_labeller(parameter_plot_labels, label_parsed))) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  labs(x = "Group-level posterior parameter", y = "Posterior density") +
  publication_theme(14.5) +
  theme(legend.position = "bottom", legend.text = element_text(size = 12)) +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_four_densities, "Supplement_alpha_beta_alpha0_beta0_distributions", 18.5, 6.3)

# All six parameter boxplots together, preserving the plots in the original
# analysis, with full group names confined to the legend for legibility.
p_all_boxes <- ggplot(all_draws_long, aes(x = group, y = value, fill = group)) +
  geom_hline(data = reference_df, aes(yintercept = reference),
             inherit.aes = FALSE, linetype = "dashed", colour = "#555555") +
  geom_boxplot(width = .64, alpha = .85, outlier.shape = NA,
               colour = "#323232", linewidth = .45) +
  facet_wrap(~parameter, scales = "free_y", ncol = 3,
             labeller = labeller(parameter =
                                   as_labeller(parameter_plot_labels, label_parsed))) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_discrete(labels = function(x) as.character(x)) +
  labs(x = "Experimental group", y = "Group-level posterior parameter") +
  publication_theme(14.5) +
  theme(legend.position = "bottom", legend.text = element_text(size = 12)) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_all_boxes, "Supplement_all_six_parameter_boxplots", 16.0, 10.0)

# The original delta/eta panel cannot include eta: the final instruction model
# has six group parameters and does not estimate eta. Retain delta's density.
p_delta_density <- ggplot(subset(all_draws_long, parameter == "mu_delta"),
                          aes(x = value, colour = group, fill = group)) +
  geom_density(alpha = .16, linewidth = 1.0, trim = TRUE) +
  geom_vline(xintercept = reference_values[["mu_delta"]], linetype = "dashed",
             colour = "#555555") +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  labs(x = expression("Belief updating (" * delta * ")"),
       y = "Posterior density") +
  publication_theme(15.5) +
  theme(legend.position = "bottom") +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_delta_density, "Supplement_delta_posterior_density", 10, 7)

p_lambda_density <- ggplot(subset(all_draws_long, parameter == "mu_lambda"),
                           aes(x = value, colour = group, fill = group)) +
  geom_density(alpha = .16, linewidth = 1.0, trim = TRUE) +
  geom_vline(xintercept = reference_values[["mu_lambda"]], linetype = "dashed",
             colour = "#555555") +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  labs(x = expression("Sequential weighting (" * lambda * ")"),
       y = "Posterior density") +
  publication_theme(15.5) +
  theme(legend.position = "bottom") +
  guides(fill = "none", colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_lambda_density, "Supplement_lambda_posterior_density", 10, 7)

# 9. OTHER SUPPLEMENTARY FIGURES --------------------------------------------
# Prior curve: an isolated log-odds transformation, NOT the full choice model.
prior <- curves[curves$kind == "prior", ]
p_prior <- ggplot(prior, aes(x = x, y = mean, colour = group, fill = group,
                             group = group)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "#444444") +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10, colour = NA) +
  geom_line(linewidth = 1.05) +
  scale_colour_manual(values = group_cols, labels = group_labels) +
  scale_fill_manual(values = group_cols, labels = group_labels) +
  scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25)) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 25)) +
  coord_fixed() +
  labs(x = "Learned prior P(Blue) (%)",
       y = "Transformed prior channel (%)") +
  publication_theme(13.0) +
  theme(legend.position = "bottom") +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE))
save_fig(p_prior, "Supplement_prior_channel_transformation", 7.2, 6.6)

# Posterior group estimates and 95% CrI for all six parameters.
labels_all <- parameter_plot_labels
all_summary <- posterior_summary
all_summary$group <- factor(all_summary$group, levels = names(group_files))
all_summary$parameter <- factor(all_summary$parameter, levels = parameters)
all_refs <- data.frame(parameter = factor(parameters, levels = parameters),
                       reference = unname(reference_values[parameters]))
p_all <- ggplot(all_summary, aes(x = group, y = mean, colour = group)) +
  geom_hline(data = all_refs, aes(yintercept = reference),
             inherit.aes = FALSE, linetype = "dashed", colour = "#555555") +
  geom_linerange(aes(ymin = lower, ymax = upper), linewidth = .75) +
  geom_point(size = 2.5) +
  facet_wrap(~parameter, scales = "free_y", ncol = 3,
             labeller = labeller(parameter = as_labeller(labels_all, label_parsed))) +
  scale_colour_manual(values = group_cols) +
  labs(x = "Experimental group", y = "Posterior mean and 95% CrI") +
  publication_theme(13.0)
save_fig(p_all, "Supplement_all_six_parameter_intervals", 11.5, 7.2)

# Between-group comparisons: use the original saved contrast table when
# available; otherwise calculate differences from independent group posteriors.
contrast_csv <- file.path(table_dir, "main_pairwise_statistics_full.csv")
contrasts <- NULL
if (file.exists(contrast_csv)) {
  candidate <- read.csv(contrast_csv, stringsAsFactors = FALSE)
  needed <- c("parameter", "group1", "group2", "mean", "lower",
              "upper", "CrI_excludes_zero")
  if (all(needed %in% names(candidate)) &&
      all(as.character(candidate$parameter) %in% parameters) &&
      all(as.character(candidate$group1) %in% names(group_files)) &&
      all(as.character(candidate$group2) %in% names(group_files))) {
    contrasts <- candidate
  }
}
if (is.null(contrasts)) {
  set.seed(4321L)
  pairs <- combn(names(draws), 2, simplify = FALSE)
  contrasts <- do.call(rbind, lapply(parameters, function(par) {
    do.call(rbind, lapply(pairs, function(pair) {
      x <- draws[[pair[1]]][[par]]
      y <- draws[[pair[2]]][[par]]
      n <- min(length(x), length(y), 4000L)
      difference <- sample(x, n) - sample(y, n)
      lo <- unname(quantile(difference, .025))
      hi <- unname(quantile(difference, .975))
      data.frame(parameter = par, group1 = pair[1], group2 = pair[2],
                 mean = mean(difference), lower = lo, upper = hi,
                 CrI_excludes_zero = (lo > 0 || hi < 0))
    }))
  }))
}
contrasts$parameter <- factor(as.character(contrasts$parameter),
                              levels = parameters)
contrasts$contrast <- paste(as.character(contrasts$group1),
                            as.character(contrasts$group2), sep = " - ")

# Show all differences as in the original analysis; 95% CrI excludes zero
# are highlighted, with no claim of multiple-comparison correction.
p_contrasts <- ggplot(contrasts,
                      aes(x = mean, y = contrast)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#555555") +
  geom_segment(aes(x = lower, xend = upper, yend = contrast,
                   colour = CrI_excludes_zero), linewidth = .72) +
  geom_point(aes(colour = CrI_excludes_zero), size = 2.2) +
  scale_colour_manual(values = c(`FALSE` = "#777777", `TRUE` = "#226C79"),
                      breaks = c("FALSE", "TRUE"),
                      labels = c("Includes zero", "Excludes zero")) +
  facet_wrap(~parameter, scales = "free_x", ncol = 3,
             labeller = labeller(parameter =
                                   as_labeller(parameter_plot_labels, label_parsed))) +
  labs(x = "Between-group posterior difference (mean and 95% CrI)",
       y = "First group minus second group", colour = "95% CrI") +
  publication_theme(14.5) +
  theme(legend.position = "bottom", legend.text = element_text(size = 12))
save_fig(p_contrasts, "Supplement_all_between_group_contrasts", 17, 11.5)

sig_contrasts <- contrasts[contrasts$CrI_excludes_zero %in% TRUE, ]
if (nrow(sig_contrasts)) {
  p_credible <- ggplot(sig_contrasts, aes(x = mean, y = contrast)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#555555") +
    geom_segment(aes(x = lower, xend = upper, yend = contrast),
                 linewidth = .75, colour = "#333333") +
    geom_point(size = 2.35, colour = "#226C79") +
    facet_wrap(~parameter, scales = "free_x", ncol = 3,
               labeller = labeller(parameter =
                                     as_labeller(parameter_plot_labels, label_parsed))) +
    labs(x = "Posterior difference (mean and 95% CrI)",
         y = "First group minus second group") +
    publication_theme(14.5)
  save_fig(p_credible, "Supplement_credible_group_contrasts", 16, 8)
}

# Figures are exported as PNGs only; RStudio previews are optional.
message("\nAll PNG figures saved to:\n", normalizePath(figure_dir), "\n")










# Open in RStudio and click Source. Results print in the Console and are also
# returned as stan_check_results in the Environment. No packages are needed.
# This reads EXISTING diagnostic reports: it does not refit or rerun PSIS-LOO.

REPORTS_ROOT <- "/Users/bty615/Documents/GitHub/reliable_info_bias/stan/results/fits/diagnostic_checks"
RUN_DIR <- ""                       # Blank selects the newest check_* run.
PRINT_MODEL_SOURCE <- TRUE          # Needed to review the reduced models.
MAX_FLAGGED_ROWS <- 20L             # Full counts and CSV paths are always shown.

print_stan_checks <- function(root = REPORTS_ROOT, run_dir = RUN_DIR,
                              print_source = PRINT_MODEL_SOURCE,
                              max_rows = MAX_FLAGGED_ROWS) {
  if (!is.numeric(max_rows) || length(max_rows) != 1L || !is.finite(max_rows) ||
      max_rows < 1 || max_rows != as.integer(max_rows))
    stop("MAX_FLAGGED_ROWS must be a positive integer.")
  if (!nzchar(run_dir)) {
    candidates <- list.dirs(root, recursive = FALSE, full.names = TRUE)
    candidates <- candidates[grepl("^check_[0-9]{8}_[0-9]{6}_[0-9]+$", basename(candidates))]
    if (!length(candidates))
      stop("No saved check_* runs found in:\n", root,
           "\nSet REPORTS_ROOT to the folder printed by check_saved_stan_fits.R.")
    run_dir <- sort(candidates, decreasing = TRUE)[1L]
  }
  if (!dir.exists(run_dir)) stop("Cannot read RUN_DIR: ", run_dir)
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  report_file <- file.path(run_dir, paste0("console_report_",
                                           format(Sys.time(), "%Y%m%d_%H%M%S"), "_", Sys.getpid(), ".txt"))
  if (file.exists(report_file)) report_file <- tempfile("console_report_", run_dir, ".txt")
  if (!file.create(report_file)) stop("Cannot save the console report in: ", run_dir)
  old_options <- options(width = 160, max.print = 100000)
  on.exit(options(old_options), add = TRUE)
  report <- character()
  emit <- function(x = "") {
    x <- as.character(x)
    cat(paste(x, collapse = "\n"), "\n", sep = "")
    cat(paste(x, collapse = "\n"), "\n", file = report_file, append = TRUE, sep = "")
    report <<- c(report, x)
  }
  title <- function(x) emit(c("", paste0("===== ", x, " =====")))
  show_table <- function(x, limit = Inf) {
    if (is.null(x)) return(invisible(NULL))
    if (!nrow(x)) { emit("(No rows.)"); return(invisible(NULL)) }
    n <- nrow(x)
    emit(capture.output(print(utils::head(x, min(n, limit)), row.names = FALSE, digits = 6)))
    if (n > limit) emit(paste("Showing", limit, "of", n, "rows; the complete table remains in its CSV."))
  }
  read_table <- function(path, required = character()) {
    if (!file.exists(path) || is.na(file.info(path)$size) || file.info(path)$size == 0) {
      emit(paste("UNAVAILABLE:", path))
      return(NULL)
    }
    tryCatch({
      x <- utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
      absent <- setdiff(required, names(x))
      if (length(absent)) stop("Missing columns: ", paste(absent, collapse = ", "))
      x
    }, error = function(e) {
      emit(paste("UNAVAILABLE:", path, "-", conditionMessage(e))); NULL
    })
  }
  show_text <- function(path, pattern = NULL) {
    if (!file.exists(path)) { emit(paste("UNAVAILABLE:", path)); return(invisible(NULL)) }
    x <- tryCatch(readLines(path, warn = FALSE), error = function(e) character())
    if (!length(x)) { emit(paste("UNAVAILABLE or empty:", path)); return(invisible(NULL)) }
    if (!is.null(pattern)) {
      x <- grep(pattern, x, value = TRUE, ignore.case = TRUE)
      if (!length(x)) x <- "No fitting settings/version fields identified in saved metadata; do not infer them from checker versions."
    }
    emit(x)
    invisible(x)
  }
  finite_stat <- function(x, fun) {
    x <- x[is.finite(x)]
    if (length(x)) fun(x) else NA_real_
  }
  title("BEGIN STAN CHECK RESULTS — COPY FROM HERE")
  emit(c(paste("Report run:", run_dir), paste("Printed:", Sys.time()),
         "These are saved results; no models or LOO calculations were rerun.",
         "READ/REPORT_WRITTEN means output was produced, not that diagnostics passed.",
         "Model and group labels are provisional hints until verified against saved source/data."))
  title("RUN STATUS, WARNINGS AND ERRORS")
  status <- read_table(file.path(run_dir, "check_status.csv"),
                       c("file", "group", "model_hint", "stage", "status", "message"))
  show_table(status)
  if (is.null(status) || !nrow(status)) emit("RUN STATUS UNAVAILABLE: completeness cannot be established.")
  if (!file.exists(file.path(run_dir, "scope.txt")))
    emit("RUN MAY BE INCOMPLETE: scope.txt is absent. Let the original checker finish before using this report.")
  folders <- list.dirs(run_dir, recursive = FALSE, full.names = TRUE)
  folders <- sort(folders[grepl("^[0-9]{3,}_", basename(folders))])
  if (!length(folders)) emit("No per-fit report folders found. Review the status/errors above.")
  results <- list()
  sources <- list()
  
  for (folder in folders) {
    file <- sub("^[0-9]+_", "", basename(folder))
    title(paste("FIT:", file))
    emit(paste("Full output folder:", folder))
    file_status <- if (!is.null(status)) status[status$file == file, , drop = FALSE] else NULL
    if (!is.null(file_status) && nrow(file_status))
      show_table(unique(file_status[, c("file", "group", "model_hint"), drop = FALSE]))
    else emit("Fit-specific status unavailable; read the complete run status above.")
    dat <- list()
    title("Sampling settings")
    dat$settings <- read_table(file.path(folder, "sampling_settings.csv"))
    show_table(dat$settings)
    title("R-hat and effective sample sizes")
    dat$parameters <- read_table(file.path(folder, "parameter_diagnostics.csv"),
                                 c("variable", "rhat", "ess_bulk", "ess_tail", "status", "ess_threshold"))
    p <- dat$parameters
    if (!is.null(p) && nrow(p)) {
      fixed <- !is.na(p$status) & p$status == "FIXED_IN_SOURCE"
      q <- p[!fixed, , drop = FALSE]
      emit(paste("Quantities screened:", nrow(q), "| Fixed quantities excluded from this summary:", sum(fixed)))
      show_table(data.frame(
        max_finite_Rhat = finite_stat(q$rhat, max),
        min_finite_bulk_ESS = finite_stat(q$ess_bulk, min),
        min_finite_tail_ESS = finite_stat(q$ess_tail, min),
        nonfinite_Rhat = sum(!is.finite(q$rhat)),
        nonfinite_bulk_ESS = sum(!is.finite(q$ess_bulk)),
        nonfinite_tail_ESS = sum(!is.finite(q$ess_tail)),
        flagged_or_missing_status = sum(is.na(q$status) | q$status != "OK_SCREEN")))
      emit(paste("Saved ESS threshold(s):", paste(unique(q$ess_threshold), collapse = ", ")))
      flags <- q[is.na(q$status) | q$status != "OK_SCREEN", , drop = FALSE]
      if (nrow(flags)) {
        # Missing diagnostics first, then largest R-hat; preserve every flag in CSV.
        flags <- flags[order(is.finite(flags$rhat), -flags$rhat, flags$ess_bulk, na.last = FALSE), ]
        emit("Flagged quantities (complete list in parameter_diagnostics.csv):")
        show_table(flags[, c("variable", "rhat", "ess_bulk", "ess_tail", "status")], max_rows)
      } else emit("No parameter rows were flagged by the saved screening rules.")
    } else emit("No parameter diagnostics available; this is not a passing result.")
    title("Sampler diagnostics by chain")
    dat$sampler <- read_table(file.path(folder, "sampler_diagnostics.csv"))
    show_table(dat$sampler)
    title("PSIS-LOO and Pareto k")
    dat$loo <- read_table(file.path(folder, "loo_estimates.csv"))
    dat$pareto_summary <- read_table(file.path(folder, "loo_diagnostic_summary.csv"))
    dat$pareto_all <- read_table(file.path(folder, "pareto_k_all.csv"), c("pareto_k"))
    show_table(dat$loo)
    show_table(dat$pareto_summary)
    if (!is.null(dat$pareto_all)) {
      all_k <- dat$pareto_all$pareto_k
      observed_k <- all_k[!is.na(all_k)]
      show_table(data.frame(max_Pareto_k = if (length(observed_k)) max(observed_k) else NA_real_,
                            infinite_k = sum(is.infinite(all_k)), missing_k = sum(is.na(all_k))))
    }
    dat$pareto_flags <- read_table(file.path(folder, "pareto_k_to_check.csv"), c("pareto_k"))
    if (!is.null(dat$pareto_flags) && nrow(dat$pareto_flags)) {
      # Keep Inf: it is a serious diagnostic problem, not a value to discard.
      k <- dat$pareto_flags[order(dat$pareto_flags$pareto_k, decreasing = TRUE, na.last = FALSE), , drop = FALSE]
      emit("Flagged observations (complete list in pareto_k_to_check.csv):")
      show_table(k, max_rows)
    } else if (!is.null(dat$pareto_flags)) {
      emit("The saved flagged-observation table has no rows; interpret this only with a completed LOO stage and the summary above.")
    }
    title("Group posterior estimates")
    dat$group_estimates <- read_table(file.path(folder, "group_posterior_summaries.csv"))
    g <- dat$group_estimates
    if (!is.null(g)) show_table(g[, setdiff(names(g), "quantity"), drop = FALSE])
    emit("Mean and median above are posterior summaries of the named group quantities, not arithmetic participant averages.")
    emit("Raw mu_pr values have not been relabelled or transformed by guessed parameter positions.")
    title("Model code checks")
    dat$model_audit <- read_table(file.path(folder, "model_code_audit.csv"), c("check", "status", "detail"))
    if (!is.null(dat$model_audit))
      for (j in seq_len(nrow(dat$model_audit)))
        emit(paste(dat$model_audit$check[j], dat$model_audit$status[j], dat$model_audit$detail[j], sep = " | "))
    title("Saved fitting metadata: settings/version fields")
    show_text(file.path(folder, "saved_fit_metadata.txt"),
              "stan_version|cmdstan_version|iter_warmup|iter_sampling|num_warmup|num_samples|num_chains|thin|save_warmup|adapt_delta|max_treedepth")
    source_path <- file.path(folder, "saved_model.stan")
    if (file.exists(source_path) && isTRUE(file.info(source_path)$size > 0)) {
      hash <- unname(tools::md5sum(source_path))
      if (!is.na(hash)) {
        if (is.null(sources[[hash]])) sources[[hash]] <- list(path = source_path, fits = character())
        sources[[hash]]$fits <- c(sources[[hash]]$fits, file)
        emit(paste("Source identifier:", hash, "(source printed once below; see provenance in model audit)"))
      }
    } else emit("Model source unavailable; model descriptions cannot be verified from filenames.")
    results[[file]] <- dat
  }
  title("HOW THE ORIGINAL ANALYSIS SUMMARISED ESTIMATES")
  show_text(file.path(run_dir, "analysis_script_audit.txt"))
  title("SOFTWARE VERSIONS FOR THE CHECKING RUN")
  emit("These versions are from the checking environment. They are not proof of the original fitting versions.")
  show_text(file.path(run_dir, "checker_software_versions.txt"))
  if (print_source) {
    title("MODEL SOURCE FOR REVIEW — EACH DISTINCT SOURCE ONCE")
    if (!length(sources)) emit("No saved model source available.")
    for (hash in names(sources)) {
      title(paste("STAN SOURCE:", hash))
      emit(c(paste("Fits using this source:", paste(sources[[hash]]$fits, collapse = ", ")),
             "Check each fit's provenance above: external source is not proof of the fitted code."))
      show_text(sources[[hash]]$path)
    }
  } else emit("Model source printing is disabled. Set PRINT_MODEL_SOURCE <- TRUE to include code for model-description review.")
  title("SCOPE AND REMAINING CHECKS")
  show_text(file.path(run_dir, "scope.txt"))
  emit(c("Parameter recovery and posterior predictive checks remain deferred.",
         "Do not rank models until model identities and the same observations in the same order are verified.",
         "A missing or unfinished check is not a pass.",
         paste("Complete copy of this console report:", report_file),
         "===== END STAN CHECK RESULTS — COPY THROUGH HERE ====="))
  invisible(list(run_dir = run_dir, report_file = report_file, status = status,
                 fits = results, source_index = sources, report_lines = report))
}

# The returned tables are also available in RStudio's Environment.
# Set options(paper_checks.print_source_only = TRUE) only for helper tests.
if (!isTRUE(getOption("paper_checks.print_source_only")))
  stan_check_results <- print_stan_checks()

















# Check model-estimated base-rate beliefs (V_B) across all five groups.
# Uses saved Stan fits: does NOT refit the model.
# V_B[n,t] is the belief BEFORE feedback on trial t.

library(cmdstanr)
library(ggplot2)

project <- path.expand('~/Documents/GitHub/reliable_info_bias')
fits_dir <- file.path(project, 'stan/results/fits/exp11_unaware')
output_dir <- file.path(project, 'stan/results/VB_checks')
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# These filenames and column names follow the existing
# ppc_learning_2channel_instr.R analysis script.
groups <- data.frame(
  group = c('Implicit Unaware', 'Implicit Aware', 'Explicit Undirected',
            'Explicit True', 'Explicit Deceptive'),
  fit_suffix = c('unaware_exp11', 'aware_exp11', 'aware_exp12',
                 'truthful_exp13', 'deceptive_exp13'),
  csv_file = c('DATA_Unaware_Exp11.csv', 'DATA_Aware_Exp11.csv',
               'DATA_Aware_Exp12.csv', 'data_priorbelief_truthful_exp13.csv',
               'data_priorbelief_deceptive_exp13.csv'),
  prior_col = c('Prior_Belief', 'Prior_Belief', 'Prior_Belief',
                'TruePrior', 'TruePrior'),
  stringsAsFactors = FALSE
)

# Trial 1 is the starting belief. Include the final pre-feedback belief.
trials <- c(1L, seq(10L, 240L, by = 10L))

# Objective base-rate colour: Blue -> 1, Red -> 2.
normalise_prior <- function(x) {
  s <- tolower(trimws(as.character(x)))
  out <- rep(NA_integer_, length(s))
  out[s %in% c('1', 'blue', 'b', '65_blue', 'blueprior') |
        grepl('blue', s, fixed = TRUE)] <- 1L
  out[s %in% c('2', 'red', 'r', '65_red', 'redprior') |
        grepl('red', s, fixed = TRUE)] <- 2L
  out
}

summarise_draws <- function(x) {
  c(mean = mean(x), low95 = unname(quantile(x, .025)),
    high95 = unname(quantile(x, .975)))
}

all_summary <- list()
all_participants <- list()

for (g in seq_len(nrow(groups))) {
  info <- groups[g, ]
  cat('\nProcessing:', info$group, '\n')
  
  data_file <- file.path(project, 'data', info$csv_file)
  fit_file <- file.path(fits_dir,
                        paste0('learning_2channel_instr_',
                               info$fit_suffix, '.rdata'))
  if (!file.exists(data_file)) stop('Missing participant data: ', data_file)
  if (!file.exists(fit_file)) stop('Missing fitted model: ', fit_file)
  
  d <- read.csv(data_file, check.names = FALSE, stringsAsFactors = FALSE)
  needed <- c('ParticipantPrivateID', 'TrialNumber', info$prior_col)
  if (!all(needed %in% names(d))) {
    stop('Missing data columns: ', paste(setdiff(needed, names(d)), collapse = ', '))
  }
  
  # IMPORTANT: Must match the participant ordering used in fitting.
  # The existing PPC script uses first appearance in the original CSV.
  subject_ids <- unique(as.character(d$ParticipantPrivateID))
  N <- length(subject_ids)
  prior <- vapply(subject_ids, function(id) {
    u <- unique(normalise_prior(d[[info$prior_col]][
      as.character(d$ParticipantPrivateID) == id]))
    if (length(u) != 1L || is.na(u)) {
      stop('Missing or inconsistent true base-rate colour for a participant in ', info$group)
    }
    u
  }, integer(1))
  
  counts <- table(as.character(d$ParticipantPrivateID))
  if (any(counts < 240L)) {
    warning('Fewer than 240 data rows for some participants in ', info$group,
            '. Confirm fitted trial indices before interpreting trial 240.')
  }
  
  env <- new.env(parent = globalenv())
  load(fit_file, envir = env)
  if (!exists('fit', envir = env, inherits = FALSE)) {
    stop('Expected an object named fit in: ', fit_file)
  }
  fit <- env$fit
  
  # Pull posterior draws of the modelled belief and the participant-level
  # decision weights. Extract only every tenth trial to limit memory use.
  vb_names <- unlist(lapply(trials, function(t) sprintf('V_B[%d,%d]', seq_len(N), t)))
  a_names <- sprintf('params[%d,4]', seq_len(N)) # participant alpha0
  b_names <- sprintf('params[%d,5]', seq_len(N)) # participant beta0
  requested <- c(vb_names, a_names, b_names)
  draws <- as.matrix(fit$draws(variables = requested, format = 'draws_matrix'))
  missing <- setdiff(requested, colnames(draws))
  if (length(missing)) {
    stop('Missing stored draw variables: ', paste(head(missing, 10), collapse = ', '),
         '. Check that CSV participant order/count matches this fitted model.')
  }
  
  alpha0 <- draws[, a_names, drop = FALSE]
  beta0 <- draws[, b_names, drop = FALSE]
  red_prior <- which(prior == 2L)
  group_rows <- list()
  
  for (t in trials) {
    names_t <- sprintf('V_B[%d,%d]', seq_len(N), t)
    vb_blue <- draws[, names_t, drop = FALSE]
    if (any(!is.finite(vb_blue)) || any(vb_blue < 0 | vb_blue > 1)) {
      stop('Invalid V_B values in ', info$group, ' on trial ', t)
    }
    
    # Align beliefs with each participant's TRUE more-frequent colour.
    learned <- vb_blue
    if (length(red_prior)) learned[, red_prior] <- 1 - vb_blue[, red_prior]
    
    # Prior contribution expressed as probability, BEFORE sample evidence.
    # Use matched posterior draws of each participant's alpha0 and beta0.
    weighted_blue <- plogis(alpha0 * qlogis(pmin(pmax(vb_blue, .001), .999)) + beta0)
    dim(weighted_blue) <- dim(vb_blue)
    weighted <- weighted_blue
    if (length(red_prior)) weighted[, red_prior] <- 1 - weighted_blue[, red_prior]
    
    for (measure in c('Learned V_B', 'Weighted prior')) {
      x <- if (measure == 'Learned V_B') learned else weighted
      s <- summarise_draws(rowMeans(x))  # posterior of group-average value
      group_rows[[length(group_rows) + 1L]] <- data.frame(
        group = info$group, n = N, trial = t, measure = measure,
        mean = s['mean'], low95 = s['low95'], high95 = s['high95'],
        participant_SD = sd(colMeans(x)), row.names = NULL
      )
    }
    
    if (t == 240L) {
      all_participants[[g]] <- data.frame(
        group = info$group,
        subject_index = seq_len(N),
        true_base_rate_colour = ifelse(prior == 1L, 'Blue', 'Red'),
        VB_mean = colMeans(learned),
        weighted_mean = colMeans(weighted),
        row.names = NULL
      )
    }
  }
  
  all_summary[[g]] <- do.call(rbind, group_rows)
  cat('Participants:', N, '| Blue base rate:', sum(prior == 1L),
      '| Red base rate:', sum(prior == 2L), '\n')
  
  rm(fit, env, draws, alpha0, beta0)
  gc(verbose = FALSE)
}

summary <- do.call(rbind, all_summary)
participant_summary <- do.call(rbind, all_participants)

# Full tables and concise output for selected trials.
write.csv(summary, file.path(output_dir, 'VB_group_trajectories.csv'), row.names = FALSE)
write.csv(participant_summary,
          file.path(output_dir, 'VB_participants_trial240.csv'), row.names = FALSE)

selected <- subset(summary, trial %in% c(1, 40, 120, 240))
selected$mean <- round(selected$mean, 3)
selected$low95 <- round(selected$low95, 3)
selected$high95 <- round(selected$high95, 3)
selected$participant_SD <- round(selected$participant_SD, 3)
print(selected[, c('group', 'trial', 'measure', 'n', 'mean', 'low95',
                   'high95', 'participant_SD')], row.names = FALSE)

p <- ggplot(summary,
            aes(x = trial, y = mean, colour = measure, fill = measure)) +
  geom_hline(yintercept = .65, linetype = 'dashed', linewidth = .45) +
  geom_hline(yintercept = .50, linetype = 'dotted', linewidth = .45) +
  geom_ribbon(aes(ymin = low95, ymax = high95), alpha = .14, colour = NA) +
  geom_line(linewidth = 1) +
  facet_wrap(~group, ncol = 2) +
  scale_x_continuous(breaks = c(1, 40, 80, 120, 160, 200, 240)) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = 'Trial (before feedback)',
       y = 'Modelled probability of the TRUE base-rate colour',
       colour = NULL, fill = NULL,
       title = 'Learned base-rate beliefs and their decision weighting',
       subtitle = 'Dashed = objective base rate (0.65); dotted = neutral (0.50); ribbons = 95% CrI of group mean') +
  theme_classic(base_size = 14) +
  theme(legend.position = 'bottom', strip.text = element_text(face = 'bold'))

ggsave(file.path(output_dir, 'VB_all_five_groups.png'), p,
       width = 12, height = 9, dpi = 300)

cat('\nSaved outputs in:', output_dir, '\n')
cat('NOTE: This uses the participant order in the original CSVs. Confirm that',
    'the Stan data-building code used that same order.\n')


















# CHECK LEARNED V_B AND WEIGHTED PRIOR: FIVE GROUPS
# Reads saved Stan fits, never refits, and fails if subject mapping cannot be verified.
# Outputs use *_validated names to preserve prior exports.
# V_B[n,t] is the model's pre-trial belief P(Blue), before feedback at t.

library(cmdstanr)
library(ggplot2)

project <- path.expand('~/Documents/GitHub/reliable_info_bias')
fits_dir <- file.path(project, 'stan/results/fits/exp11_unaware')
output_dir <- file.path(project, 'stan/results/VB_checks')
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

groups <- data.frame(
  group = c('Implicit Unaware', 'Implicit Aware', 'Explicit Undirected',
            'Explicit True', 'Explicit Deceptive'),
  fit_suffix = c('unaware_exp11', 'aware_exp11', 'aware_exp12',
                 'truthful_exp13', 'deceptive_exp13'),
  csv_file = c('DATA_Unaware_Exp11.csv', 'DATA_Aware_Exp11.csv',
               'DATA_Aware_Exp12.csv', 'data_priorbelief_truthful_exp13.csv',
               'data_priorbelief_deceptive_exp13.csv'),
  prior_col = c('Prior_Belief', 'Prior_Belief', 'Prior_Belief',
                'TruePrior', 'TruePrior'),
  order_col = c('ResponseButtonOrder', 'ResponseButtonOrder',
                'Manipulation_ResponseButtonOrder', 'ResponseButtonOrder',
                'ResponseButtonOrder'),
  stringsAsFactors = FALSE
)
trials <- sort(unique(c(1L, seq(10L, 240L, 10L))))

normalise_prior <- function(x) {
  s <- tolower(trimws(as.character(x)))
  b <- s %in% c('1', 'blue', 'b', '65_blue', 'blueprior') |
    grepl('blue', s, fixed = TRUE)
  r <- s %in% c('2', 'red', 'r', '65_red', 'redprior') |
    grepl('red', s, fixed = TRUE)
  if (any((b & r) | (!b & !r))) {
    stop('Unrecognised or ambiguous prior colour: ',
         paste(unique(s[(b & r) | (!b & !r)]), collapse = ', '))
  }
  ifelse(b, 1L, 2L)
}

stats <- function(x) {
  c(mean = mean(x), low95 = unname(quantile(x, .025)),
    high95 = unname(quantile(x, .975)))
}

# In the source fitting script for Experiment 3, the participant IDs were
# sorted before making Stan arrays, and "subjs" was saved with the fit.
# Never silently assume that first appearance in a CSV is the Stan order.
# When saved "subjs" is absent, use a unique exact match against the fitted
# choice and feedback histories, if "data_list" was also saved.
verify_fit_ids <- function(env, d, info) {
  id <- as.character(d$ParticipantPrivateID)
  ids_csv <- unique(id)
  if (exists('data_list', envir = env, inherits = FALSE)) {
    dl <- get('data_list', envir = env, inherits = FALSE)
  } else {
    dl <- NULL
  }
  if (exists('subjs', envir = env, inherits = FALSE)) {
    ids_fit <- as.character(get('subjs', envir = env, inherits = FALSE))
    cat('  Participant mapping: using subjs saved in the fitted model.\n')
  } else {
    if (is.null(dl) || !all(c('choice', 'feedback', 'Tsubj') %in% names(dl))) {
      stop('Cannot verify participant ordering for ', info$group,
           ': fit lacks saved subjs and data_list. ',
           'Find the original fitting-data participant order rather than assuming CSV order.')
    }
    cat('  No saved subjs: recovering subject mapping from fitted choice/feedback histories.\n')
    by_id <- split(d, id)
    histories <- lapply(by_id, function(x) {
      x <- x[order(as.numeric(as.character(x$TrialNumber))), , drop = FALSE]
      order_button <- suppressWarnings(as.integer(as.character(x[[info$order_col]])))
      response <- suppressWarnings(as.integer(as.character(x$Response)))
      correct <- suppressWarnings(as.integer(as.character(x$CorrectResponse)))
      if (anyNA(order_button) || anyNA(response) || anyNA(correct) ||
          !all(order_button %in% 0:1) || !all(response %in% 0:1) ||
          !all(correct %in% 0:1)) stop('Invalid response/button codes in ', info$group)
      list(y = ifelse(response == order_button, 1L, 2L),
           fb = as.integer(correct == order_button))
    })
    ids_fit <- character(nrow(dl$choice))
    for (n in seq_along(ids_fit)) {
      tcount <- as.integer(dl$Tsubj[n])
      y <- as.integer(dl$choice[n, seq_len(tcount)])
      fb <- as.integer(dl$feedback[n, seq_len(tcount)])
      candidates <- names(histories)[vapply(histories, function(h) {
        identical(as.integer(h$y), y) && identical(as.integer(h$fb), fb)
      }, logical(1))]
      if (length(candidates) != 1L)
        stop('Participant ', n, ' in the fitted data has ', length(candidates),
             ' exact CSV matches in ', info$group, '. Cannot verify mapping.')
      ids_fit[n] <- candidates
    }
  }
  if (anyNA(ids_fit) || anyDuplicated(ids_fit) ||
      length(ids_fit) != length(ids_csv) || !setequal(ids_fit, ids_csv)) {
    stop('The saved fitted subjects do not match the CSV participants for ', info$group)
  }
  # Additional fail-closed check: verify that the fitted likelihood really
  # used these response and feedback sequences, when data_list is available.
  if (!is.null(dl) && all(c('choice', 'feedback', 'Tsubj') %in% names(dl))) {
    if (length(ids_fit) != nrow(dl$choice)) stop('Stan data N differs from CSV in ',info$group)
    for (n in seq_along(ids_fit)) {
      x <- d[id == ids_fit[n], , drop = FALSE]
      x <- x[order(as.numeric(as.character(x$TrialNumber))), , drop = FALSE]
      tcount <- as.integer(dl$Tsubj[n])
      if (nrow(x) != tcount) stop('Different trial counts for fitted subject ',n,' in ',info$group)
      button <- as.integer(as.character(x[[info$order_col]]))
      response <- as.integer(as.character(x$Response))
      correct <- as.integer(as.character(x$CorrectResponse))
      y <- ifelse(response == button, 1L, 2L)
      fb <- as.integer(correct == button)
      if (anyNA(y) || anyNA(fb) ||
          !identical(as.integer(y), as.integer(dl$choice[n, seq_len(tcount)])) ||
          !identical(as.integer(fb), as.integer(dl$feedback[n, seq_len(tcount)]))) {
        stop('Fitted choice/feedback mismatch for subject ',n,' in ',info$group,
             '. STOP: do not interpret V_B until the fitted dataset is matched.')
      }
    }
    cat('  Choice and feedback sequences match the saved Stan input.\n')
  } else {
    cat('  No saved Stan data_list: subject IDs verified, but fitted response histories unavailable.\n')
  }
  ids_fit
}

all_summary <- list()
all_participants <- list()

for (g in seq_len(nrow(groups))) {
  info <- groups[g, ]
  cat('\nProcessing: ', info$group, '\n', sep = '')
  data_file <- file.path(project, 'data', info$csv_file)
  fit_file <- file.path(fits_dir,
                        paste0('learning_2channel_instr_', info$fit_suffix, '.rdata'))
  if (!file.exists(data_file)) stop('Missing participant CSV: ', data_file)
  if (!file.exists(fit_file)) stop('Missing fitted model: ', fit_file)
  d <- read.csv(data_file, check.names = FALSE, stringsAsFactors = FALSE)
  needed <- c('ParticipantPrivateID','TrialNumber',info$prior_col,
              info$order_col,'Response','CorrectResponse')
  if (!all(needed %in% names(d)))
    stop('Missing CSV columns: ', paste(setdiff(needed,names(d)),collapse=', '))
  if (anyNA(d$ParticipantPrivateID) || anyNA(d$TrialNumber) ||
      anyDuplicated(d[c('ParticipantPrivateID','TrialNumber')]))
    stop('Invalid or duplicate participant/trial records in ', info$group)
  
  env <- new.env(parent = globalenv())
  load(fit_file, envir = env)
  if (!exists('fit', envir = env, inherits = FALSE))
    stop('No object fit in ', fit_file)
  fit <- env$fit
  subject_ids <- verify_fit_ids(env, d, info)
  N <- length(subject_ids)
  
  prior <- vapply(subject_ids, function(id) {
    values <- unique(normalise_prior(d[[info$prior_col]][
      as.character(d$ParticipantPrivateID) == id]))
    if (length(values) != 1L) stop('Inconsistent true base-rate colour: ',id)
    values
  }, integer(1))
  if (any(table(as.character(d$ParticipantPrivateID)) != 240L)) {
    stop('Expected exactly 240 trials per subject; fitted-data alignment requires review.')
  }
  
  vnames <- unlist(lapply(trials, function(t)
    sprintf('V_B[%d,%d]', seq_len(N),t)))
  anames <- sprintf('params[%d,4]',seq_len(N))
  bnames <- sprintf('params[%d,5]',seq_len(N))
  requested <- c(vnames, anames, bnames)
  draws <- tryCatch(as.matrix(fit$draws(variables=requested,
                                        format='draws_matrix')),
                    error=function(e) stop('Cannot extract posterior draws: ',conditionMessage(e)))
  missing <- setdiff(requested,colnames(draws))
  if(length(missing)) stop('Missing fitted variables: ',paste(head(missing,8),collapse=', '))
  a <- draws[,anames,drop=FALSE]
  b <- draws[,bnames,drop=FALSE]
  red <- which(prior == 2L)
  group_rows <- list()
  
  for(t in trials) {
    names_t <- sprintf('V_B[%d,%d]',seq_len(N),t)
    vb <- draws[,names_t,drop=FALSE]
    if(any(!is.finite(vb)) || any(vb<0 | vb>1))
      stop('Invalid V_B in ',info$group,' trial ',t)
    learned <- vb
    if(length(red)) learned[,red] <- 1-vb[,red]
    weighted_blue <- plogis(a*qlogis(pmin(pmax(vb,0.001),0.999))+b)
    weighted <- weighted_blue
    if(length(red)) weighted[,red] <- 1-weighted_blue[,red]
    
    # Crucially: compute differences on the SAME posterior draws.
    difference <- weighted-learned
    for(measure in c('Learned V_B','Weighted prior','Weighted minus learned')) {
      x <- if (measure == 'Learned V_B') learned else
        if (measure == 'Weighted prior') weighted else difference
      s <- stats(rowMeans(x))
      group_rows[[length(group_rows)+1L]] <- data.frame(
        group=info$group,n=N,trial=t,measure=measure,
        mean=unname(s['mean']),low95=unname(s['low95']),
        high95=unname(s['high95']),
        participant_SD=sd(colMeans(x)),row.names=NULL
      )
    }
    if(t==240L) {
      all_participants[[g]] <- data.frame(
        group=info$group,subject_index=seq_len(N),
        true_base_rate_colour=ifelse(prior==1L,'Blue','Red'),
        VB_mean=colMeans(learned),weighted_mean=colMeans(weighted),
        difference_mean=colMeans(difference),row.names=NULL)
    }
  }
  all_summary[[g]] <- do.call(rbind,group_rows)
  cat('VERIFIED: ',N,' subjects; ',sum(prior==1L),' Blue base-rate; ',
      sum(prior==2L),' Red base-rate.\n',sep='')
  rm(env,fit,draws,a,b)
  gc(verbose=FALSE)
}

summary <- do.call(rbind,all_summary)
participants <- do.call(rbind,all_participants)
write.csv(summary,file.path(output_dir,'VB_group_trajectories_validated.csv'),row.names=FALSE)
write.csv(participants,file.path(output_dir,'VB_participants_trial240_validated.csv'),row.names=FALSE)
selected <- subset(summary,trial %in% c(1,40,120,240))
print(selected[,c('group','trial','measure','n','mean','low95','high95')],row.names=FALSE)

p <- ggplot(subset(summary,measure %in% c('Learned V_B','Weighted prior')),
            aes(x=trial,y=mean,colour=measure,fill=measure))+
  geom_hline(yintercept=.65,linetype='dashed',linewidth=.45)+
  geom_hline(yintercept=.50,linetype='dotted',linewidth=.45)+
  geom_ribbon(aes(ymin=low95,ymax=high95),alpha=.14,colour=NA)+
  geom_line(linewidth=1)+facet_wrap(~group,ncol=2)+
  scale_x_continuous(breaks=c(1,40,80,120,160,200,240))+
  scale_y_continuous(limits=c(0,1))+
  labs(x='Trial (before feedback)',
       y='Modelled probability of the TRUE base-rate colour',
       colour=NULL,fill=NULL,
       title='Learned base-rate beliefs and their decision weighting',
       subtitle='Dashed = objective base rate (0.65); dotted = neutral (0.50); ribbons = 95% CrI of group mean')+
  theme_classic(base_size=14)+
  theme(legend.position='bottom',strip.text=element_text(face='bold'))
ggsave(file.path(output_dir,'VB_all_five_groups_validated.png'),p,
       width=12,height=9,dpi=300)
cat('\nSaved VALIDATED results in: ',output_dir,'\n',sep='')

