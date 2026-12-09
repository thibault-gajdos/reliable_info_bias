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

| File | Models | Base-rate term |
|---|---|---|
| `constant_bias.stan` | `no_bias` | none |
| | `constant_bias` | o · K, one mean of K per group |
| `base_rate_learning.stan` | `ideal_learner` | ℓ(V_B), with α₀ = 1 and δ = 1 |
| | `learning` | α₀ · ℓ(V_B) |
| | `learning_instruction` | α₀ · ℓ(V_B) + β₀ · c (Experiment 13 only) |
| | `learning_no_decay` | as `learning_instruction` in Experiment 13 and as `learning` otherwise, with δ = 1 |
| | `learning_conservative` | as `learning_no_decay`, with each feedback weighted by κ in the belief update |
| | `learning_full` | α₀ · ℓ(V_B), with δ and κ free; in Experiment 13, + β₀ · c, and the prior mean V₀ of the instructed colour free |
| | `learning_only` | ℓ(V_B) (α₀ = 1), with δ and κ free |
| | `learning_only_no_decay` | ℓ(V_B) (α₀ = 1, δ = 1), with κ free |
| | `instruction_learning_no_decay` | ℓ(V_B) (α₀ = 1, δ = 1), with κ and V₀ free (Experiment 13 only) |
| | `learning_full_no_decay` | α₀ · ℓ(V_B) + β₀ · c (δ = 1), with κ and V₀ free (Experiment 13 only) |
| | `instruction_only` | ℓ(V_B) (α₀ = 1, δ = κ = 1), with V₀ free (Experiment 13 only) |
| | `distortion_instruction` | α₀ · ℓ(V_B) + β₀ · c (δ = κ = 1), with V₀ free (Experiment 13 only) |
| | `distortion_learning` | α₀ · ℓ(V_B), with δ and κ free; in Experiment 13, + β₀ · c |
| | `instruction_learning` | ℓ(V_B) (α₀ = 1), with δ, κ and V₀ free (Experiment 13 only) |

Models by channel. Distortion: α₀ (and β₀ in Experiment 13). Instruction: V₀ (Experiment 13 only).
Learning: δ and κ. A channel that is off takes its default: α₀ = 1 and β₀ = 0; V₀ = 1/2; δ = κ = 1.
`ideal_learner`: no channel; `learning_no_decay`: distortion only; `learning_full`: all three.
In Experiments 11 and 12, `distortion_learning` is the same model as `learning_full`.
In `instruction_only` and `distortion_instruction`, the effect of V₀ vanishes after a few trials: a prior of strength 2 is outweighed by a few feedbacks of full weight (κ = 1).
These two models are then expected to predict as `ideal_learner` and `learning_no_decay`, with V₀ not informed.

Where δ is free, δ = inv_logit(μ + σz), with the prior μ ~ N(3, 2): the memory horizon 1/(1 − δ) has a prior median of about 21 trials and a 95% prior interval of about 1.4 to 1000 trials.

In all models, the samples enter as Σ σₛ · e^(λ(s − n)) · (α · ℓ(πₛ) + β).
V_B is the belief about the frequency of Blue, learned from the feedback with forgetting δ and, in the models where κ is free, a weight κ on each feedback.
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
