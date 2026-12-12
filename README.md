# reliable_info_bias

Choice models of the reliability task with a base rate (Experiments 11, 12 and 13).
Each trial combines samples with stated reliabilities and a bias towards a reference
colour: the instructed colour in Experiment 13, the majority colour of the feedback in
Experiments 11 and 12.

## Layout

| Folder | Content |
|---|---|
| `R/` | R scripts, run from the project root |
| `stan/` | Stan models (compiled executables are not tracked) |
| `data/` | Data files, one per group of subjects |
| `results/` | Fits, LOO, analyses and comparisons written by the scripts |

## Scripts (`R/`)

| File | Content |
|---|---|
| `fit_model.R` | Fits one model to one experiment: `Rscript R/fit_model.R <experiment> <model> [adapt_delta]`. Writes `results/fits/<experiment>/<model>.rdata` and `results/loo/<experiment>/<model>.rdata`. |
| `analyse_fit.R` | Diagnostics, population and subject parameters, pairs plots, posterior predictive checks and the constant bias K for one fit: `Rscript R/analyse_fit.R <experiment> <model>`. Writes `results/analysis/<experiment>/<model>/`. |
| `compare_fits.R` | LOO comparison of the models within each experiment, and K across models: `Rscript R/compare_fits.R [experiment ...]`. Writes `results/comparison/`. |
| `prepare_data_exp13.R` | Builds the Experiment 13 data files from the raw files. Its paths point to the machine where it was written. |

Experiments: `exp11` (Unaware and Aware subjects together), `exp12` (Undirected),
`exp13` (True and Deceptive subjects together).

## Models (`stan/`)

The models of `base_rate_learning.stan` combine channels. A model's name lists the channels that are on.

| Channel | Parameters | Default when off |
|---|---|---|
| distortion | α₀ | α₀ = 1 |
| instruction, offset form (Experiment 13 only) | β₀ | β₀ = 0 |
| instruction, prior form (Experiment 13 only) | V₀ | V₀ = 1/2 |
| learning | κ | κ = 1 |
| forgetting | δ | δ = 1 |

| File | Models | Experiments |
|---|---|---|
| `constant_bias.stan` | `no_bias`: no base-rate term | all |
| | `constant_bias`: o · K, one mean of K per group | all |
| `base_rate_learning.stan` | `ideal_learner`: ℓ(V_B), no channel | all |
| | `distortion`, `learning`, `distortion_learning` | all |
| | `offset`, `prior`, `distortion_offset`, `distortion_prior`, `offset_learning`, `prior_learning`, `distortion_offset_learning`, `distortion_prior_learning` | 13 |
| | `distortion_learning_forgetting` (control) | all |
| | `distortion_offset_learning_forgetting` (control) | 13 |
| `base_rate_learning_groups.stan` | `distortion_learning_smooth` (check) | all |
| | `offset_learning_smooth`, `prior_learning_smooth` (checks) | 13 |
| | `distortion_learning_labels` (check) | 11 |
| | `offset_learning_labels` (check) | 13 |

The base-rate term of `base_rate_learning.stan` is α₀ · ℓ(V_B) + β₀ · c.
The controls add forgetting to the best models.
`base_rate_learning_groups.stan` is `base_rate_learning.stan` with two additions, used only by the checks.
In the `_smooth` models, each feedback is replaced by the subject's frequency of Blue feedback over the session: the belief then depends on the trial number only, not on the sequence of feedback.
In the `_labels` models, some parameters have one population mean per label (Unaware and Aware in Experiment 11; True and Deceptive in Experiment 13): `distortion_learning_labels` for α, α₀ and κ; `offset_learning_labels` for α, β₀ and κ. The mean of the second label is the mean of the first plus a difference d (prior N(0, 1)). `ratio_alpha`, `ratio_alpha0` and `ratio_kappa` are the ratios of the population medians, `diff_beta0` the difference of the means.
In `prior` and `distortion_prior`, the effect of V₀ vanishes after a few trials: a prior of strength 2 is outweighed by a few feedbacks of full weight (κ = 1).
These two models are then expected to predict as `ideal_learner` and `distortion`, with V₀ not informed.

Where δ is free, δ = inv_logit(μ + σz), with the prior μ ~ N(3, 2): the memory horizon 1/(1 − δ) has a prior median of about 21 trials and a 95% prior interval of about 1.4 to 1000 trials.

In all models, the samples enter as Σ σₛ · e^(λ(s − n)) · (α · ℓ(πₛ) + β).
V_B is the belief about the frequency of Blue, learned from the feedback, with a weight κ on each feedback and forgetting δ.
The initial belief is uniform, except in the models where V₀ is free (Experiment 13): a Beta density of strength 2 whose mean for the instructed colour is V₀.
c = ±1 is the instructed colour (0 without instruction); o = ±1 is the reference colour.

## Data (`data/`)

| File | Group |
|---|---|
| `data_priorbelief_unaware_exp11.rdata`, `DATA_Unaware_Exp11.csv` | Experiment 11, Unaware |
| `data_priorbelief_aware_exp11.rdata`, `DATA_Aware_Exp11.csv` | Experiment 11, Aware |
| `data_priorbelief_aware_exp12.rdata`, `DATA_Aware_Exp12.csv` | Experiment 12, Undirected |
| `data_priorbelief_truthful_exp13.rdata` / `.csv` | Experiment 13, True |
| `data_priorbelief_deceptive_exp13.rdata` / `.csv` | Experiment 13, Deceptive |

The scripts read the `.rdata` files.

## Results (`results/`)

| Folder | Content |
|---|---|
| `fits/<experiment>/<model>.rdata` | Fitted model (not tracked; rebuilt by `fit_model.R`) |
| `loo/<experiment>/<model>.rdata` | PSIS-LOO result |
| `analysis/<experiment>/<model>/` | `report.txt`, tables (`.csv`) and figures for one fit; one pairs plot per subject in `pairs_subjects/` |
| `comparison/` | `loo_comparison.txt` and `.csv`, `constant_bias.csv` |

## Set-up

Stan models are fitted with cmdstanr.
