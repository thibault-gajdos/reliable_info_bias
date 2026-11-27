#!/bin/bash -l
#SBATCH --job-name=exp13_instr
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=48:00:00
#SBATCH --array=1-2
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
set -euo pipefail
module load R/4.5.1
export R_LIBS_USER="$HOME/Rlibs"
export CMDSTAN="$HOME/.cmdstan/cmdstan-2.39.0"
export STAN_NUM_THREADS=5
groups=(truthful deceptive)
Rscript fit.R "${groups[SLURM_ARRAY_TASK_ID-1]}"
