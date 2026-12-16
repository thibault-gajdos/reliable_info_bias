#!/bin/bash
## Model-recovery comparison of one study, after its fits.
## From model_recovery_cluster/: sbatch slurm/compare.sh A 10   (study B: B 5)
#SBATCH --partition=Calcul
#SBATCH --job-name=compare
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=./output/compare_%j.log
#SBATCH --error=./error/compare_%j.err
#SBATCH --mail-user=thibault.gajdos@univ-amu.fr
#SBATCH --mail-type=END,FAIL

STUDY=${1:-A}
NREPS=${2:-10}
echo "SLURM Job ID: ${SLURM_JOB_ID} | study ${STUDY} | node $(hostname) | start $(date)"
Rscript R/recovery_compare.R --study=${STUDY} --n_reps=${NREPS}
STATUS=$?
echo "End $(date) | exit code ${STATUS}"
exit ${STATUS}
