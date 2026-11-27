#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
project="${1:-$HOME/Documents/GitHub/reliable_info_bias}"
files=()
for group in truthful deceptive; do
  file="$project/data/data_priorbelief_${group}_exp13.rdata"
  if [[ ! -s "$file" ]]; then echo "Missing dataset: $file" >&2; exit 1; fi
  files+=("$file")
done
host=bty615@login.hpc.qmul.ac.uk
run=Apocrita_exp13_instr/$(date -u +%Y%m%dT%H%M%SZ)-$$
ssh "$host" "umask 077; mkdir -p Apocrita_exp13_instr && mkdir '$run' && mkdir '$run/data' '$run/logs'"
scp learning_2channel_instr.stan fit.R job.sh "$host:$run/"
scp "${files[@]}" "$host:$run/data/"
echo "Cluster run directory: ~/$run"
ssh "$host" "cd '$run' && sbatch job.sh"
