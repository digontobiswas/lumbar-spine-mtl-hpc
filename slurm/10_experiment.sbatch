#!/usr/bin/env bash
# GPU job: one full experiment (S1 -> S4 + evaluation). Resumable: re-submit after a time-limit kill.
# Submit from $SCRATCH/lumbar:
#   sbatch --export=ALL,NAME=full code/slurm/10_experiment.sbatch
#   sbatch --export=ALL,NAME=anatomy,EXTRA="data.seg_target=anatomy" code/slurm/10_experiment.sbatch
#   sbatch --export=ALL,NAME=baseline_seg_only,BASELINE=1 code/slurm/10_experiment.sbatch   # single-task control
#SBATCH --job-name=lumbar-exp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00          # gpu partition limit is 3 days; resubmit to continue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SCRATCH/lumbar/code/slurm/env.sh"

: "${NAME:?set NAME, e.g. sbatch --export=ALL,NAME=full ...}"
nvidia-smi || true
python3 --version
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# ${EXTRA:+--set $EXTRA} is intentionally unquoted: EXTRA may hold several space-separated key=value pairs.
python3 tools/run_experiment.py --name "$NAME" ${BASELINE:+--baseline} ${EXTRA:+--set $EXTRA}
