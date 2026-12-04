#!/usr/bin/env bash
# CPU job: preprocess raw SPIDER data and write data/splits.json.
# Submit from $SCRATCH/lumbar (so that the relative logs/ path below exists):
#   cd $SCRATCH/lumbar && mkdir -p logs && sbatch code/slurm/01_preprocess.sbatch
#SBATCH --job-name=lumbar-prep
#SBATCH --partition=cpu          # EDIT: CPU partition name on your cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00          # EDIT: respect the partition time limit
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

source "$SCRATCH/lumbar/code/slurm/env.sh"

python3 tools/preprocess.py --raw data/raw --out data/processed --workers "${SLURM_CPUS_PER_TASK:-4}"
python3 tools/make_splits.py --processed data/processed --out data/splits.json
