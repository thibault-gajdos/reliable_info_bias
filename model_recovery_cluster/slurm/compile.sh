#!/bin/bash
## Compile the Stan models of model_recovery_cluster/ on a Calcul node.
## From model_recovery_cluster/: sbatch slurm/compile.sh
#SBATCH --partition=Calcul
#SBATCH --job-name=compile
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=./output/compile_%j.log
#SBATCH --error=./error/compile_%j.err

echo "SLURM Job ID: ${SLURM_JOB_ID} | node $(hostname) | start $(date)"
Rscript R/compile_model.R
STATUS=$?
echo "End $(date) | exit code ${STATUS}"
exit ${STATUS}
