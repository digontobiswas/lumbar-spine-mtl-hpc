#!/usr/bin/env bash
# Submit every ablation of configs/ablations_spineuni.yaml (and optionally the dense baselines) through 20_spineuni.sbatch.
# Run from $SCRATCH/lumbar:  bash code/slurm/submit_ablations.sh [--baselines] [--only name1,name2]
set -euo pipefail
mkdir -p logs
SB=code/slurm/20_spineuni.sbatch
FILES="code/configs/ablations_spineuni.yaml"
ONLY=""
for a in "$@"; do
  case "$a" in
    --baselines) FILES="$FILES code/configs/baselines_seg.yaml" ;;
    --only) ;;
    *) ONLY="$a" ;;
  esac
done
NAMES=$(python3 - $FILES <<'PY'
import sys, yaml
for f in sys.argv[1:]:
    print(" ".join(yaml.safe_load(open(f))))
PY
)
for n in $NAMES; do
  if [[ -n "$ONLY" && ",$ONLY," != *",$n,"* ]]; then continue; fi
  J=$(sbatch --parsable --job-name="$n" --export=ALL,NAME="$n",ABLATION="$n" "$SB")
  echo "$n : job $J"
done
