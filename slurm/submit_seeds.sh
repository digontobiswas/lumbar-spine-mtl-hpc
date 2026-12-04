#!/usr/bin/env bash
# 3 seeds of SpineUni and uni_segonly on the official split (names end in __seedS).
# Run from $SCRATCH/lumbar:  bash code/slurm/submit_seeds.sh
set -euo pipefail
mkdir -p logs
UNI=code/slurm/20_spineuni.sbatch
for S in 1 2 3; do
  echo "uni seed $S     : $(sbatch --parsable --job-name=uni-s$S --export=ALL,NAME=uni__seed$S,SEED=$S $UNI)"
  echo "segonly seed $S : $(sbatch --parsable --job-name=segonly-s$S --export=ALL,NAME=uni_segonly__seed$S,SEGONLY=1,SEED=$S $UNI)"
done
