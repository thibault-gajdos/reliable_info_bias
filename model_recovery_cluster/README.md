# Model recovery for the base-rate models (cluster)

Model recovery for the models of `../R/fit_model.R`, following the procedure of
Ota et al. (2026, PLoS Comput Biol 22: e1014818): simulate data sets from each
generating model on a grid of population parameters, fit all candidate models,
select the model with the highest ELPD (PSIS-LOO), and build the confusion and
inversion matrices. The same fits give the parameter recovery of each
generating model fitted to its own data.

## Overview

| Step | Where | R script | Launched by | Output |
|---|---|---|---|---|
| 0. Designs of Exp 12 and 13 | already done | `R/prepare_designs.R` | by hand | `data/design_exp1*.rds` |
| 1. Compile the two Stan files | cluster | `R/compile_model.R` | `slurm/compile.sh` | `stan/base_rate_learning`, `stan/base_rate_learning_groups` |
| 2. Simulate and fit one data set (one array task per data set) | cluster | `R/recovery_fit.R` | `slurm/recovery.sh` | `results/<study>/{loo,summary,truth}/` |
| 3. Confusion and inversion matrices, classes, parameter recovery | cluster | `R/recovery_compare.R` | `slurm/compare.sh` | `results/<study>/compare/` |
| 4. Pairs of models, calibration against the real data | Mac | `R/recovery_extra.R` | by hand | `results/<study>/compare/extra_*` |

`R/recovery_setup.R` holds the definitions used by all scripts (studies, models,
grids, population values, job grid, simulation). `slurm/submit.sh` submits steps
1 to 3 of one study, chained. Step 4 runs on the Mac because it reads the LOO
of the real data in `../results/loo/`, which is not on the cluster.

All figures are in `results/<study>/compare/`:

| Figure | Content | Written by |
|---|---|---|
| `recovery.pdf` | Confusion and inversion matrices, classes, parameter recovery (population and subjects) | `R/recovery_compare.R` |
| `extra_gaps.png` | ELPD differences of selected pairs, one point per data set, with the real value | `R/recovery_extra.R` |
| `extra_gaps_grid.png` | Study A: mean ELPD differences over the grid of alpha0 and kappa | `R/recovery_extra.R` |
| `extra_recovery.png` | Recovery of the population base-rate parameters | `R/recovery_extra.R` |

## Two studies

| Study | Design | Candidate models |
|---|---|---|
| A | Exp 12: 26 subjects, 240 trials, no instruction | `ideal_learner`, `distortion`, `learning`, `distortion_learning`, `distortion_learning_smooth` |
| B | Exp 13: 49 subjects (25 True, 24 Deceptive), 240 trials | `offset`, `distortion_offset`, `offset_learning`, `prior_learning`, `distortion_offset_learning`, `distortion_prior_learning` |

The designs are the real sequences of samples and feedback (the feedback does
not depend on the choices); only the choices are simulated. Exp 11 and 12 have
the same protocol, so study A covers both; 26 subjects is the least favourable
case.

## Simulation

- Population medians of the base-rate parameters: a grid (`grid_values` in
  `R/recovery_setup.R`).
  - Study A: alpha0 in {0.3, 0.6, 1.5, 2.5}, kappa in {0.002, 0.005, 0.02, 0.1}:
    41 combinations (1 + 4 + 4 + 16 + 16).
  - Study B: alpha0 in {0.4, 2.0}, kappa in {0.003, 0.01, 0.05},
    beta0 in {0.2, 0.45}, V0 in {0.58, 0.65}: 42 combinations.
  - A parameter that is not free takes its default (alpha0 = 1, beta0 = 0,
    kappa = 1, V0 = 1/2). The grids avoid alpha0 = 1 and a kappa large enough to
    saturate the belief within a few trials, which would make a model equal to a
    nested one.
- Each repetition jitters the population medians (`jitter_sd`).
- Subject parameters: population median and standard deviation, with the
  parametrisation of `base_rate_learning.stan`. Samples (alpha, beta, lambda):
  values estimated on the real data, the same for all generating models.
  Base-rate parameters: standard deviations `sigma_base`.
- delta = 1 in all models.
- `distortion_learning_smooth` is `distortion_learning` with each feedback
  replaced by the subject's frequency of Blue feedback over the session: the
  belief depends on the trial number only, not on the sequence of feedback. It
  is simulated in the same way, and fitted with
  `stan/base_rate_learning_groups.stan` (real feedback).

## Files

| File | Content |
|---|---|
| `R/prepare_designs.R` | Builds `data/design_exp12.rds` and `data/design_exp13.rds` from `../data/`. Already run; the `.rds` files are included. |
| `R/recovery_setup.R` | Studies, models, grids, population values, job grid, simulation. |
| `R/compile_model.R` | Compiles `stan/base_rate_learning.stan` and `stan/base_rate_learning_groups.stan` once, before the jobs. |
| `R/recovery_fit.R` | One job: simulates one data set and fits all models of the study. |
| `R/recovery_compare.R` | Confusion and inversion matrices, classes, parameter recovery. |
| `R/recovery_extra.R` | ELPD differences of selected pairs of models, calibration against the real data, population parameter recovery. Run on the Mac (reads `../results/loo/`). |
| `slurm/recovery.sh` | SLURM array script, one task per data set. |
| `slurm/compile.sh` | SLURM job: compiles the Stan models. |
| `slurm/compare.sh` | SLURM job: `R/recovery_compare.R` for one study. |
| `slurm/submit.sh` | Submits compile, fits and comparison of one study, chained. |
| `stan/base_rate_learning.stan` | Copy of `../stan/base_rate_learning.stan`. |
| `stan/base_rate_learning_groups.stan` | Copy of `../stan/base_rate_learning_groups.stan` (smooth model). |
| `renv.lock`, `.Rprofile`, `renv/` | renv environment of `reliable_info/model_recovery` (same packages). |

## Full procedure

**1. Copy the sources to the cluster** (on the Mac, from `model_recovery_cluster/`;
the first time, also copy `data/`, `renv.lock`, `.Rprofile` and `renv/activate.R`):

```bash
rsync -avR R slurm stan/base_rate_learning.stan stan/base_rate_learning_groups.stan README.md \
  cluster:reliable_info_bias/model_recovery_cluster/
```

**2. Fit on the cluster** (in a bash shell, not eshell, from
`~/reliable_info_bias/model_recovery_cluster/`):

```bash
Rscript -e 'renv::restore()'          # first time only
Rscript R/recovery_fit.R --study=A --list=yes   # job grid and number of jobs
bash slurm/submit.sh A n05            # study A: 410 tasks (41 combinations x 10 reps)
bash slurm/submit.sh B n05            # study B: 210 tasks (42 combinations x 5 reps)
```

`slurm/submit.sh` only submits three jobs chained by dependencies
(`slurm/compile.sh`; `slurm/recovery.sh <study> <reps>` as an array; 
`slurm/compare.sh <study> <reps>`), and keeps the given Calcul node free. It
appends the job numbers and the md5 sums of the scripts and Stan files to
`submissions.log`.

**3. Complete the missing fits, if any.** A job whose LOO files all exist is
skipped, so `bash slurm/submit.sh <study> <node>` completes an interrupted
study. To resubmit only some tasks (their numbers are given by
`Rscript R/recovery_fit.R --study=B --list=yes`):

```bash
jid=$(sbatch --parsable --array=32,34,36 slurm/recovery.sh B 5)
sbatch --dependency=afterany:$jid slurm/compare.sh B 5
```

The seeds depend on the data set
(study, generating model, combination, repetition), not on the task number:
increasing the number of repetitions keeps the existing data sets.

**4. Bring the results back** (on the Mac, from `model_recovery_cluster/`):

```bash
rsync -av cluster:reliable_info_bias/model_recovery_cluster/results/ results/
```

**5. Additional analyses** (on the Mac, from `model_recovery_cluster/`; the
first time, `Rscript -e 'renv::restore()'`):

```bash
Rscript R/recovery_extra.R --study=A --n_reps=10
Rscript R/recovery_extra.R --study=B --n_reps=5
```

Options of `R/recovery_fit.R` (`--key=value`): `study`, `job_id`, `n_reps`,
`n_chains` (4), `threads_per_chain` (2), `iter_warmup` (1000), `iter_sampling`
(1000), `adapt_delta` (0.95 for A, 0.99 for B), `max_treedepth` (12).
`slurm/recovery.sh` asks for 8 cores: 4 chains x 2 threads.

## Run time (rough estimate)

The jobs run on the partition `Calcul` (5 nodes of at least 32 cores and
128 GB; no time limit). A job uses 8 cores (4 chains of 2 threads) and 16 GB,
so about 20 jobs run at the same time.

A fit takes about 5 to 10 minutes in study A (26 subjects) and 10 to 25
minutes in study B (49 subjects, adapt_delta = 0.99), with 1000 + 1000
iterations. A job fits 5 models in study A (about 0.5 to 1.5 hours) and 6 in
study B (about 1.5 to 7 hours). In total, about 300 to 500 job-hours for
study A (410 jobs) and 300 to 600 job-hours for study B (210 jobs).

## Outputs (`results/<study>/`)

| Folder or file | Content |
|---|---|
| `loo/<job>_fitted-<model>.rds` | PSIS-LOO object of each fit |
| `summary/<job>_fitted-<model>.rds` | Convergence (max R-hat, min ESS, divergences), posterior summaries of the population and subject parameters, run time |
| `truth/<job>.rds` | Generating parameters (population and subjects) and simulated choices |
| `compare/` | Written by `R/recovery_compare.R` and `R/recovery_extra.R` (see below) |

The fits themselves are not kept (each would take several hundred MB).

`R/recovery_compare.R` writes, in `results/<study>/compare/`:

- `confusion.csv`, `inversion.csv`: selection by the highest ELPD, as in Ota et
  al. (2026);
- `classes.csv`: for each generating model, the proportion of data sets where
  it is *retrieved* (best by more than 2 SE of the ELPD difference), *tied*
  (within 2 SE of the best), or *misattributed* (another model better by more
  than 2 SE). With nested models, data from a reduced model are often tied with
  the larger model;
- `recovery_by_dataset.csv`, `parameter_recovery.csv`;
- `recovery.pdf`: matrices, classes, and parameter recovery (true value against
  posterior median, population and subject levels).

A data set is excluded if one of its fits has max R-hat of 1.1 or more, or 50
divergences or more.

`R/recovery_extra.R` writes, in `results/<study>/compare/`:

- `extra_pairwise.csv`: for each complete data set, the true population values, the
  winner, and the ELPD difference (with its SE) of selected pairs of models
  (A: DL-D, DL-L, DL-S; B: DOL-DO, OL-DO, OL-O, OL-PL, DOL-DPL);
- `extra_real.csv`: the same differences on the real data (Exp 12 for A, Exp 13 for B);
- `extra_gaps_by_combo.csv`: mean differences by generating model and grid combination;
- `extra_calibration.csv`: proportion of simulated data sets whose difference is at
  least as large as the real one;
- `extra_fits.csv`, `extra_recovery_population.csv`: ELPD, convergence and population
  medians of each fit; true and recovered base-rate parameters;
- `extra_gaps.png`, `extra_gaps_grid.png` (A), `extra_recovery.png`.

Abbreviations: D distortion, L learning, DL distortion_learning,
S distortion_learning_smooth, O offset, DO distortion_offset, OL offset_learning,
PL prior_learning, DOL distortion_offset_learning, DPL distortion_prior_learning.
