#!/bin/bash
## Study A (5 models, with distortion_learning_smooth): compile, fit, compare.
## From model_recovery_cluster/: bash slurm/submit_A.sh <Calcul node to leave free>
## Only submits three SLURM jobs chained by dependencies; nothing is computed here.
set -euo pipefail
FREE_NODE=${1:?"give the Calcul node to leave free (sinfo -N -p Calcul)"}
mkdir -p output error
C=$(sbatch --parsable --exclude=${FREE_NODE} slurm/compile.sh)
F=$(sbatch --parsable --exclude=${FREE_NODE} --dependency=afterok:${C} --array=1-410 slurm/recovery.sh A 10)
M=$(sbatch --parsable --exclude=${FREE_NODE} --dependency=afterany:${F} slurm/compare.sh A 10)
{
  echo "$(date '+%F %T') | study A | free node ${FREE_NODE} | compile ${C} | fit ${F} | compare ${M}"
  md5sum R/*.R stan/*.stan slurm/*.sh | sed 's/^/    /'
} | tee -a submissions.log
