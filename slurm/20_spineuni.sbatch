#!/usr/bin/env bash
# GPU job: one SpineUni experiment (S1..S6 + evaluation). Resumable: re-submit after a time-limit kill.
# Submit from $SCRATCH/lumbar (login node has internet, compute nodes do not):
#   sbatch --export=ALL,NAME=uni code/slurm/20_spineuni.sbatch
#   sbatch --export=ALL,NAME=uni_segonly,SEGONLY=1 code/slurm/20_spineuni.sbatch
#   sbatch --export=ALL,NAME=uni_notext,EXTRA="text.encoder=learned" code/slurm/20_spineuni.sbatch
# Optional env: ABLATION=<entry of configs/ablations_spineuni.yaml | baselines_seg.yaml>, JOINT=1, SEED=<int>, SPLIT=<foldK>.
#SBATCH --job-name=lumbar-uni
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00          # gpu partition limit is 3 days; resubmit to continue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SCRATCH/lumbar/code/slurm/env.sh"

: "${NAME:?set NAME, e.g. sbatch --export=ALL,NAME=uni ...}"
# No internet on compute nodes: T5 weights are read from the local cache filled by tools/fetch_text_model.py.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=data/hf_cache TOKENIZERS_PARALLELISM=false
nvidia-smi || true
python3 --version
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# ${EXTRA:+--set $EXTRA} is intentionally unquoted: EXTRA may hold several space-separated key=value pairs.
python3 tools/run_uni.py --name "$NAME" ${EXTRA:+--set $EXTRA} ${SEGONLY:+--seg_only} ${JOINT:+--joint_scratch} \
    ${ABLATION:+--ablation $ABLATION} ${SEED:+--seed $SEED} ${SPLIT:+--split $SPLIT}
