#!/usr/bin/env bash
# Sourced by every job script. PARAM Shakti: `python` is 2.7 -> always use `python3`; compute nodes have NO internet,
# so create the venv and install requirements on the LOGIN node first:
#   python3 -m venv $SCRATCH/lumbar/venv && source $SCRATCH/lumbar/venv/bin/activate
#   pip install torch   # (match the cluster CUDA) ; pip install -r requirements.txt
# Layout assumed: $SCRATCH/lumbar/{code,venv,logs}; data under $SCRATCH/lumbar/code/data/{raw,processed}.
set -euo pipefail

# PARAM Shakti modules: same as when the venv was created (venv base = drift_env base Python); torch bundles CUDA 12.1
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || source /etc/profile 2>/dev/null || true
module load apps/python/3.10.13/modulefile
module load compiler/cuda/12.4
set -u

set +u   # some venv activate scripts reference unset variables
source "$SCRATCH/lumbar/venv/bin/activate"
set -u

cd "$SCRATCH/lumbar/code"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
