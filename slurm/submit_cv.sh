#!/usr/bin/env bash
# 5-fold cross-validation: {SpineUni, uni_segonly, SpineMTNet, single-task baseline} x fold0..fold4.
# Run names end in __foldK so tools/collect_results.py aggregates mean +- s.d. over folds.
# Run from $SCRATCH/lumbar:  bash code/slurm/submit_cv.sh
set -euo pipefail
mkdir -p logs
UNI=code/slurm/20_spineuni.sbatch
MT=code/slurm/10_experiment.sbatch
for K in 0 1 2 3 4; do
  F=fold$K
  echo "uni$K        : $(sbatch --parsable --job-name=uni-$F --export=ALL,NAME=uni__$F,SPLIT=$F $UNI)"
  echo "segonly$K    : $(sbatch --parsable --job-name=segonly-$F --export=ALL,NAME=uni_segonly__$F,SEGONLY=1,SPLIT=$F $UNI)"
  echo "mtnet$K      : $(sbatch --parsable --job-name=mtnet-$F --export=ALL,NAME=full__$F,EXTRA="data.split=$F" $MT)"
  echo "baseline$K   : $(sbatch --parsable --job-name=base-$F --export=ALL,NAME=baseline_seg_only__$F,BASELINE=1,EXTRA="data.split=$F" $MT)"
done
