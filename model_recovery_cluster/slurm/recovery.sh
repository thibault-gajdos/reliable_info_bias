#!/bin/bash
## Model recovery: one array task = one simulated data set (all models fitted).
## From model_recovery_cluster/, after Rscript R/compile_model.R:
##   sbatch --array=1-410 slurm/recovery.sh A 10   # study A: 41 combinations, 10 reps
##   sbatch --array=1-210 slurm/recovery.sh B 5    # study B: 42 combinations, 5 reps
## Number of jobs: Rscript R/recovery_fit.R --study=A --list=yes
#SBATCH --partition=Calcul
#SBATCH --mem-per-cpu=2G
#SBATCH --ntasks-per-node=8
#SBATCH --output=./output/log_%A_%a.log
#SBATCH --error=./error/log_%A_%a.err
#SBATCH --mail-user=thibault.gajdos@univ-amu.fr
#SBATCH --mail-type=END,FAIL

STUDY=${1:-A}
NREPS=${2:-10}
echo "SLURM Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | study ${STUDY} | node $(hostname) | start $(date)"
Rscript R/recovery_fit.R --study=${STUDY} --job_id=${SLURM_ARRAY_TASK_ID} \
  --n_reps=${NREPS} --n_chains=4 --threads_per_chain=2
STATUS=$?
echo "End $(date) | exit code ${STATUS}"
exit ${STATUS}
