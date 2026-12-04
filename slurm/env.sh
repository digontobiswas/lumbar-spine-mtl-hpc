#!/usr/bin/env bash
# Sourced by every job script. PARAM Shakti: `python` is 2.7 -> always use `python3`; compute nodes have NO internet,
# so create the venv and install requirements on the LOGIN node first:
#   python3 -m venv $SCRATCH/lumbar/venv && source $SCRATCH/lumbar/venv/bin/activate
#   pip install torch   # (match the cluster CUDA) ; pip install -r requirements.txt
# Layout assumed: $SCRATCH/lumbar/{code,venv,logs}; data under $SCRATCH/lumbar/code/data/{raw,processed}.
set -euo pipefail

# EDIT: fill in the module names from `module avail` (python3 / cuda / cudnn ...), then uncomment.
# module load python/3.9
# module load cuda/12.1

set +u   # some venv activate scripts reference unset variables
source "$SCRATCH/lumbar/venv/bin/activate"
set -u

cd "$SCRATCH/lumbar/code"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
