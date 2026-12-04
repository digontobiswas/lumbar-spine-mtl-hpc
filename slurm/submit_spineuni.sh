#!/usr/bin/env bash
# Submit the three core SpineUni jobs. Run from $SCRATCH/lumbar:  bash code/slurm/submit_spineuni.sh [--notext]
set -euo pipefail
mkdir -p logs
SB=code/slurm/20_spineuni.sbatch
J1=$(sbatch --parsable --job-name=uni --export=ALL,NAME=uni "$SB");                     echo "uni          : job $J1"
J2=$(sbatch --parsable --job-name=uni-segonly --export=ALL,NAME=uni_segonly,SEGONLY=1 "$SB"); echo "uni_segonly  : job $J2"
if [[ "${1:-}" == "--notext" ]]; then
  J3=$(sbatch --parsable --job-name=uni-notext --export=ALL,NAME=uni_notext,EXTRA="text.encoder=learned" "$SB"); echo "uni_notext   : job $J3"
fi
