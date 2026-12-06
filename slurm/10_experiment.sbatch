#!/usr/bin/env bash
# GPU job: one full experiment (S1 -> S4 + evaluation). Auto-resubmits itself before the time limit (slurm/autoresume.sh).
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
#SBATCH --time=3-00:00:00          # gpu partition limit is 3 days
#SBATCH --signal=B:USR1@900        # 15 min before the limit: stop + auto-resubmit (slurm/autoresume.sh)
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SCRATCH/lumbar/code/slurm/env.sh"

: "${NAME:?set NAME, e.g. sbatch --export=ALL,NAME=full ...}"
nvidia-smi || true
python3 --version
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# ${EXTRA:+--set $EXTRA} is intentionally unquoted: EXTRA may hold several space-separated key=value pairs.
source "$SCRATCH/lumbar/code/slurm/autoresume.sh"
run_with_autoresume "$SCRATCH/lumbar/code/slurm/10_experiment.sbatch" \
  python3 tools/run_experiment.py --name "$NAME" ${BASELINE:+--baseline} ${EXTRA:+--set $EXTRA}
