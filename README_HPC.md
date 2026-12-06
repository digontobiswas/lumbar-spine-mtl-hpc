# Running SpineMTNet on PARAM Shakti (Slurm)

This guide takes you from an empty cluster account to the two runs the paper needs:
the full SpineMTNet and the `anatomy` ablation, both trained and evaluated with the same code.

Throughout, `$SCRATCH` is your scratch directory. Run every command on the **login node** unless it says `sbatch`.
Remember the cluster rules: use `python3`, not `python`; submit jobs from `$SCRATCH`; compute nodes have no internet.

## 0. PARAM Shakti rules this setup follows

From the official guidelines (hpc.iitkgp.ac.in: User Guidelines, Best Practices, Job Scheduling):

| Where | What goes there | Quota / retention |
|---|---|---|
| `/home/$USER` | applications and environments: `~/venvs/lumbar` (Python venv, **no conda**) | 40 GB soft / 50 GB hard, kept, backed up |
| `/scratch/$USER/lumbar` | code, SPIDER data, preprocessed volumes, runs, logs | 2 TB soft, **purged after ~30-60 days**, not backed up |
| your PC | backup of final checkpoints, eval JSON/CSV, figures | |

- Submit every job from `/scratch/$USER` (`cd $SCRATCH/lumbar` before `sbatch`).
- Login nodes are only for editing, file transfer, `pip install`, short checks and `sbatch`. Never train, preprocess or run the test suite there.
- Partitions: `shared` (1-36 cores, 3 days) for preprocessing; `gpu` (`--gres=gpu:1`, 3 days) for training; `medium` gives whole 40-core nodes only.
- No spaces in file or directory names on the cluster.
- After each finished experiment, copy `runs/<exp>/eval_*` and `best.pt` to `~/results/lumbar/` and download them to your PC.
- GPU jobs (`10_experiment.sbatch`, `20_spineuni.sbatch`) resubmit themselves: Slurm sends `USR1` 15 min before
  the 3-day limit, `slurm/autoresume.sh` stops training and submits the same job again, which resumes from `last.pt`
  and skips finished stages. A crash does not resubmit. Cap: `MAX_RESUBMITS` (default 6). Look for `[autoresume]`
  lines in the `.out` log; stop a chain with `scancel` on the newest job.
- Check usage with `myquota` (or `lfs quota -hu $USER /home` and `lfs quota -hu $USER /scratch`).

---

## 1. Create the folder structure

```bash
cd $SCRATCH
mkdir -p lumbar/{code,data/raw,data/processed,runs,logs,wheels}
ls lumbar
```

Layout:

```
$SCRATCH/lumbar/
  code/            the repository (this zip, or git clone)
  data/raw/        SPIDER as downloaded from Zenodo
  data/processed/  pre-processed .npy volumes (created by the preprocessing job)
  runs/            checkpoints, logs, evaluation results
  logs/            Slurm .out / .err files
  wheels/          offline Python wheels (only if pip cannot reach PyPI)
  venv/            Python virtual environment
```

## 2. Put the code on the cluster

Push the code to GitHub from your laptop, then:

```bash
cd $SCRATCH/lumbar
git clone https://github.com/digontobiswas/<repo-name>.git code
```

Alternatively, copy the zip and unzip it into `code`:

```bash
scp lumbar-spine-mtl-hpc.zip <user>@<login-node>:$SCRATCH/lumbar/
cd $SCRATCH/lumbar && unzip lumbar-spine-mtl-hpc.zip && mv lumbar-spine-mtl-hpc/* code/
```

The code reads `data/` and writes `runs/` relative to its own folder. Link them to the folders you just created, so that data and results stay outside the code:

```bash
cd $SCRATCH/lumbar
ln -s $SCRATCH/lumbar/data code/data
ln -s $SCRATCH/lumbar/runs code/runs
ls -l code/data code/runs        # both must point to $SCRATCH/lumbar/...
```

## 3. Download SPIDER from Zenodo (login node)

The dataset is Zenodo record 10159290, *SPIDER – Lumbar spine segmentation in MR images*, v4, CC BY 4.0.
It contains four files, about 3.8 GB in total:

| File | Size | MD5 |
|---|---|---|
| images.zip | 3.7 GB | 7a9fa44aac0c72e2937bdef62cff88db |
| masks.zip | 58.2 MB | 49861ff25a0108b3b69d0ce808ae51dc |
| overview.csv | 119.9 kB | f9a808d2cf67844baa32114a1a769fde |
| radiological_gradings.csv | 34.4 kB | a5b7a6ad7fb4daa0bfa650b716f026f6 |

Download them inside `screen`, so the transfer survives a dropped SSH connection. Screen sessions live on the login node; note which one you are on.

```bash
screen -S spider
cd $SCRATCH/lumbar/data/raw
BASE=https://zenodo.org/records/10159290/files
for f in images.zip masks.zip overview.csv radiological_gradings.csv; do
  wget -c --tries=20 --timeout=60 -O "$f" "$BASE/$f?download=1"
done
```

`-c` resumes a partial download, so you can rerun the loop safely. Detach with `Ctrl-A D` and reattach later with `screen -r spider`.

If `wget` is missing or fails on SSL, use curl:

```bash
curl -L -C - --retry 20 -o images.zip "$BASE/images.zip?download=1"
```

Check the files against the MD5 sums from the table:

```bash
cat > md5.txt <<'EOF'
7a9fa44aac0c72e2937bdef62cff88db  images.zip
49861ff25a0108b3b69d0ce808ae51dc  masks.zip
f9a808d2cf67844baa32114a1a769fde  overview.csv
a5b7a6ad7fb4daa0bfa650b716f026f6  radiological_gradings.csv
EOF
md5sum -c md5.txt          # every line must say OK
```

Unzip:

```bash
unzip -q images.zip && unzip -q masks.zip
ls images | head ; ls images | wc -l      # expect *_t1.mha, *_t2.mha, *_t2_SPACE.mha (447 series)
ls masks  | wc -l
du -sh .
```

If the cluster cannot reach zenodo.org at all, download the four files on your laptop and copy them over:

```bash
scp images.zip masks.zip overview.csv radiological_gradings.csv <user>@<login-node>:$SCRATCH/lumbar/data/raw/
```

## 4. Python environment (login node)

```bash
cd $SCRATCH/lumbar
module avail python 2>&1 | head -30       # pick a Python 3.9+ module whose pip has SSL
module load <python-module>                # EDIT
mkdir -p $HOME/venvs
python3 -m venv $HOME/venvs/lumbar
source $HOME/venvs/lumbar/bin/activate
python3 -m pip install --upgrade pip
```

Install PyTorch for the cluster's CUDA version. Check it with `nvidia-smi` on a GPU node, or with `module avail cuda`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121   # EDIT cu118 / cu121 to match
pip install --only-binary=:all: -r code/requirements.txt   # CentOS 7 / gcc 4.8: never build from source
python3 -c "import torch, SimpleITK, scipy, sklearn; print(torch.__version__)"
```

**If pip cannot reach PyPI.** On Shakti, the module Python can lack SSL. If that happens, build a wheel folder on your laptop with Python 3.10 and copy it over:

```bash
# on the laptop (Linux or WSL), same Python minor version as the cluster venv:
pip download torch --index-url https://download.pytorch.org/whl/cu121 \
    --platform manylinux2014_x86_64 --python-version 3.10 --only-binary=:all: -d wheels
pip download -r requirements.txt --platform manylinux2014_x86_64 --python-version 3.10 \
    --only-binary=:all: -d wheels
scp -r wheels <user>@<login-node>:$SCRATCH/lumbar/
# on the cluster:
pip install --no-index --find-links $SCRATCH/lumbar/wheels torch -r code/requirements.txt
```

## 5. Edit `code/slurm/env.sh` and the `#SBATCH` headers

- In `env.sh`, add the same `module load` lines you used in step 4.
- In `01_preprocess.sbatch` and `10_experiment.sbatch`, set the partition names and time limits (lines marked `# EDIT`).
  `sinfo -s` lists the partitions. GPU jobs usually need `--gres=gpu:1`.

## 6. Pre-process (CPU job, about 1 hour)

```bash
cd $SCRATCH/lumbar
sbatch code/slurm/01_preprocess.sbatch
squeue -u $USER
tail -f logs/lumbar-prep-<jobid>.out
```

The job writes `data/processed/series/*.npy` and `data/splits.json`. It should report **150 / 27 / 39** patients for train / val / test. Look at a few QC images in `data/processed/qc/` before training.

## 7. Train and evaluate (GPU jobs)

**First, a 1-epoch GPU test (about 30 minutes).** The code was tested end to end on CPU, but mixed precision on the GPU can only be checked on the cluster:

```bash
cd $SCRATCH/lumbar
sbatch --time=02:00:00 --export=ALL,NAME=gpucheck,EXTRA="train.epochs=1 aggregate.epochs=2" code/slurm/10_experiment.sbatch
```

The `.out` file must show `cuda True`, all four stages and a `=== TEST SUMMARY ===`. If it fails, send me the `.err` file. When it passes, delete `runs/gpucheck_*`.

Then submit the full model and the anatomy ablation. Each job runs S1 → S2 → S3 → S4 → evaluation:

```bash
cd $SCRATCH/lumbar
bash code/slurm/submit_full_and_anatomy.sh
# or one at a time:
sbatch --export=ALL,NAME=full code/slurm/10_experiment.sbatch
sbatch --export=ALL,NAME=anatomy,EXTRA="data.seg_target=anatomy" code/slurm/10_experiment.sbatch
```

The runs are resumable. If a job hits the time limit, submit the same command again and it continues from the last finished epoch.

On the lab A2000 each experiment took about 10 GPU-hours. A V100 or A100 is faster.

## 8. Results

```
runs/full_s4/eval_t2/test_summary.json            full model, refined mask
runs/anatomy_s4/eval_t2/test_summary.json         anatomy ablation
python3 code/tools/compare.py runs/full_s4/eval_t2 runs/anatomy_s4/eval_t2   # paired Wilcoxon on Dice
```

**Important for the paper.** This is new code with a new train/validation draw, so it will not reproduce the old numbers exactly. Report the anatomy ablation as the difference from the **full model re-run with this same code**, not against the old table values. Send me both `test_summary.json` files and I will put the row into Table 4.


---

# SpineUni (unified model) - how to run

**Reports are templated.** SPIDER has no free-text radiology reports. The report task generates a short structured text
from a deterministic template of the per-disc gradings (structured reporting), not free text; report metrics measure how well the
structured fields are reproduced.

## 1. Fetch the text model on the login node (internet)

```bash
cd $SCRATCH/lumbar/code
source ../venv/bin/activate
pip install transformers sentencepiece        # only needed for the T5 text path
python3 tools/fetch_text_model.py             # t5-small -> data/hf_cache, verified with local_files_only=True
```
Compute nodes load it offline (`20_spineuni.sbatch` exports `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=data/hf_cache`).
If the cache is missing, training stops with an error instead of silently falling back to learned task embeddings (which would make the main run identical to the `uni_notext` ablation). Set `text.allow_fallback=true` only on purpose. If pip or the download fails on SSL, run this script on your PC and `scp -r data/hf_cache` to `$SCRATCH/lumbar/code/data/`.

## 2. Submit the jobs (from `$SCRATCH/lumbar`)

```bash
bash code/slurm/submit_spineuni.sh          # uni, uni_segonly (same-recipe single-task control); add --notext for uni_notext
bash code/slurm/submit_ablations.sh         # all 14 ablations (configs/ablations_spineuni.yaml); --baselines adds U-Net / Att-U-Net / UNet++
bash code/slurm/submit_seeds.sh             # 3 seeds of uni and uni_segonly (official split)
bash code/slurm/submit_cv.sh                # 5 folds x {uni, uni_segonly, SpineMTNet, single-task baseline}
sbatch code/slurm/30_nnunet.sbatch          # nnU-Net v2 (own venv; see header of the script and tools/nnunet_export.py)
```
Single run by hand: `python3 tools/run_uni.py --name uni [--seed 1] [--split fold0] [--seg_only] [--ablation uni_notext]`.
Stages: S1 seg -> S2 det -> S3 cls -> S4 report -> S5 joint -> S6 MIL+report, each in `runs/<name>_uniK/`
(`best.pt, last.pt, history.csv, log.txt, config.json, env.json, DONE`), resumable (re-submit after a time-limit kill).

## 3. Results

```
runs/<name>_uni6/eval_t2/{val,test}_summary.json, test_segmentation_per_series.csv, test_discs_{oracle,e2e}.csv,
                        test_reports.json, efficiency.json   (+ robustness.json with `evaluate.py --uni --robustness`)
python3 code/tools/collect_results.py       # -> results/ablation_table.csv, significance.csv, calibration.csv, tab_*.tex, TOPSIS
python3 code/tools/topsis_rank.py --csv results/ablation_table.csv [--entropy]
python3 code/tools/make_figures.py          # file-based figures; --only qualitative detection queries mil saliency need --ckpt
python3 code/tools/compare.py runs/uni_uni6/eval_t2 runs/uni_segonly_uni1/eval_t2   # paired Wilcoxon on Dice
```
Run names: the full model is `--name uni`; seeds / folds are `<name>__seedS` / `<name>__foldK` (aggregated as mean +- s.d.).
Extra evaluations: `tools/evaluate.py --uni --ckpt ... --sequence t1` (sequence transfer), `--robustness` (noise, bias field,
ghosting, down-sampling), `tools/eval_external.py` (external folder + label-mapping YAML), `tools/eval_predictions.py` (nnU-Net outputs).
For T2-SPACE: `tools/preprocess.py --sequences t2 t2_SPACE` writes `<out>_t2_SPACE`, then evaluate with `--set data.root=<out>_t2_SPACE eval.tag=t2space`.

**GPU caveat.** All code was exercised on CPU only. The mixed-precision path of the new stages (bf16/fp16 autocast with two
optimisers and a shared GradScaler), the T5 text path and large-input memory use have not been run on a GPU: do a 1-epoch GPU check first
(`EXTRA="train.epochs=1 train.iters_per_epoch=20 aggregate.epochs=2 report_train.epochs=2"`).
