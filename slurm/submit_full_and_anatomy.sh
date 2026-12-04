#!/usr/bin/env bash
# Submit the full SpineMTNet and the `anatomy` ablation (optionally also the single-task baseline).
# Run from $SCRATCH/lumbar:  bash code/slurm/submit_full_and_anatomy.sh [--baseline]
set -euo pipefail
mkdir -p logs
SB=code/slurm/10_experiment.sbatch

JOB_FULL=$(sbatch --parsable --job-name=lumbar-full --export=ALL,NAME=full "$SB")
echo "full    : job $JOB_FULL"
JOB_ANAT=$(sbatch --parsable --job-name=lumbar-anatomy --export=ALL,NAME=anatomy,EXTRA="data.seg_target=anatomy" "$SB")
echo "anatomy : job $JOB_ANAT"

if [[ "${1:-}" == "--baseline" ]]; then
  # Same script; BASELINE=1 makes it call `run_experiment.py --baseline`.
  JOB_BASE=$(sbatch --parsable --job-name=lumbar-baseline --export=ALL,NAME=baseline_seg_only,BASELINE=1 "$SB")
  echo "baseline: job $JOB_BASE"
fi
