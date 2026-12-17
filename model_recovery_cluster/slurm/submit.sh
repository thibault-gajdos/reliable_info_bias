#!/bin/bash
## One study: compile, fit all data sets, compare. From model_recovery_cluster/:
##   bash slurm/submit.sh A n05     # study A: 410 tasks (41 combinations x 10 reps)
##   bash slurm/submit.sh B n05     # study B: 210 tasks (42 combinations x 5 reps)
##   bash slurm/submit.sh A12 n05   # study A12: 150 tasks (5 models x 30 data sets)
##   bash slurm/submit.sh B13 n05   # study B13: 80 tasks (4 models x 20 data sets)
## The second argument is the Calcul node to leave free (sinfo -N -p Calcul).
## Only submits three SLURM jobs chained by dependencies; nothing is computed here.
## Data sets whose fits all exist are skipped, so the same command completes an
## interrupted study.
set -euo pipefail
STUDY=${1:?"give the study (A or B)"}
FREE_NODE=${2:?"give the Calcul node to leave free (sinfo -N -p Calcul)"}
case ${STUDY} in
  A) NREPS=10; NTASKS=410 ;;
  B) NREPS=5;  NTASKS=210 ;;
  A12) NREPS=30; NTASKS=150 ;;
  B13) NREPS=20; NTASKS=80 ;;
  *) echo "Unknown study: ${STUDY}" >&2; exit 1 ;;
esac
mkdir -p output error
C=$(sbatch --parsable --exclude=${FREE_NODE} slurm/compile.sh)
F=$(sbatch --parsable --exclude=${FREE_NODE} --dependency=afterok:${C} --array=1-${NTASKS} slurm/recovery.sh ${STUDY} ${NREPS})
M=$(sbatch --parsable --exclude=${FREE_NODE} --dependency=afterany:${F} slurm/compare.sh ${STUDY} ${NREPS})
{
  echo "$(date '+%F %T') | study ${STUDY} | free node ${FREE_NODE} | compile ${C} | fit ${F} | compare ${M}"
  md5sum R/*.R stan/*.stan slurm/*.sh | sed 's/^/    /'
} | tee -a submissions.log
