#!/usr/bin/env bash
# nnU-Net v2 baseline (Dataset501 exported by tools/nnunet_export.py): plan/preprocess, train 2d and 3d_fullres fold 0
# with nnUNetTrainer_250epochs, predict the test cases. nnU-Net lives in its OWN venv (not in requirements.txt):
#   export NNUNET_VENV=$SCRATCH/lumbar/venv_nnunet ; export nnUNet_raw=... nnUNet_preprocessed=... nnUNet_results=...
# Submit from $SCRATCH/lumbar:  sbatch code/slurm/30_nnunet.sbatch
#SBATCH --job-name=lumbar-nnunet
#SBATCH --partition=gpu          # EDIT: GPU partition name
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1             # EDIT
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00          # EDIT
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${NNUNET_VENV:?point NNUNET_VENV to the venv in which nnunetv2 is installed}"
: "${nnUNet_raw:?}" "${nnUNet_preprocessed:?}" "${nnUNet_results:?}"
set +u; source "$NNUNET_VENV/bin/activate"; set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" PYTHONUNBUFFERED=1
D=501
nnUNetv2_plan_and_preprocess -d $D --verify_dataset_integrity -c 2d 3d_fullres
for CFG in 2d 3d_fullres; do
  nnUNetv2_train $D $CFG 0 -tr nnUNetTrainer_250epochs --npz
  nnUNetv2_predict -d $D -i "$nnUNet_raw/Dataset${D}_SpineIVD/imagesTs" -o "$nnUNet_results/pred_${CFG}_fold0" \
      -c $CFG -f 0 -tr nnUNetTrainer_250epochs
done
# evaluate with OUR 3D metrics (run in the main venv):
#   python3 tools/eval_predictions.py --pred $nnUNet_results/pred_2d_fold0 --name nnunet_2d
echo "done"
