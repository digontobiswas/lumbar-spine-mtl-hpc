# SpineMTNet re-implementation for HPC (Slurm) — implementation spec

Purpose: re-implement, from scratch and cleanly, the lumbar-spine multi-task pipeline described in the paper
(Elsevier draft, "Does degeneration grading help intervertebral disc segmentation?"), so that on a Linux HPC
(PARAM Shakti, Slurm, NVIDIA GPU, no internet on compute nodes) we can run:
  (a) the full SpineMTNet (S1→S2→S3→S4→evaluation), and
  (b) the `anatomy` ablation (same pipeline, `data.seg_target=anatomy`),
and compare them on the official test split. Everything is plain Python (`python3`), driven by YAML configs,
launched by `sbatch` scripts. No notebooks, no custom CUDA extensions, no conda.

Write clean, readable code from scratch (no copy-paste from other repos). Type hints and short docstrings.
Keep each file focused. Target Python 3.9+ and PyTorch ≥ 2.0.

---------------------------------------------------------------------------------------------------
## 0. Repository layout (create exactly this)

```
lumbar-spine-mtl-hpc/
  README_HPC.md                  # (written later by the reviewer; leave a stub)
  requirements.txt               # torch excluded (installed separately for the cluster CUDA); numpy, scipy,
                                 # SimpleITK, pandas, scikit-learn, pyyaml, tqdm
  configs/
    base.yaml                    # all defaults (see §8)
    stage1_seg.yaml  stage2_clinical.yaml  stage3_joint.yaml  stage4_aggregate.yaml
    baseline_seg_only.yaml       # single-task control (same backbone, clinical off)
    debug_cpu.yaml               # tiny widths, 1 epoch, few slices -> used by the smoke test
  spinemtl/
    __init__.py  config.py  utils.py
    data/  __init__.py  preprocess.py  splits.py  labels.py  dataset.py  augment.py
    models/ __init__.py  blocks.py  saa.py  resenc_unet.py  disc_former.py  refine.py  aggregator.py  multitask.py  regions.py
    losses/ __init__.py  seg.py  clinical.py  weighting.py
    engine/ __init__.py  trainer.py  aggregate.py  evaluator.py  metrics.py  schedule.py
  tools/
    preprocess.py   make_splits.py   train.py   evaluate.py   run_experiment.py   make_synthetic.py
  slurm/
    env.sh                       # module loads + venv activation (edit-me placeholders), cd to repo
    01_preprocess.sbatch         # CPU job: preprocess + splits
    10_experiment.sbatch         # GPU job: run_experiment.py --name $NAME [--set ...] (resumable)
    submit_full_and_anatomy.sh   # submits the two experiments
  tests/
    test_smoke.py                # end-to-end on synthetic data, CPU, < ~5 min
```

---------------------------------------------------------------------------------------------------
## 1. Raw data (SPIDER, Zenodo record 10159290)

After unzipping on the cluster:
```
data/raw/images/<id>_t1.mha, <id>_t2.mha, <id>_t2_SPACE.mha     (sagittal MR series, MetaImage)
data/raw/masks/<id>_t1.mha,  <id>_t2.mha, <id>_t2_SPACE.mha     (same grid as the image)
data/raw/overview.csv              # one row per series; columns include: new_file_name (e.g. "1_t2"),
                                   # subset ("training" | "validation"), Manufacturer, MagneticFieldStrength
data/raw/radiological_gradings.csv # columns: Patient, IVD label, Modic, UP endplate, LOW endplate,
                                   # Spondylolisthesis, Disc herniation, Disc narrowing, Disc bulging, Pfirrman grade
```
Make the raw-dir layout tolerant: find images/masks recursively (zip may add a top folder).

Mask label values (SPIDER): vertebrae 1..99 (individual vertebra ids), spinal canal = 100,
intervertebral discs = 200 + k (k = 1.. bottom-up positional index; e.g. 201 is the lowest visible disc).
`radiological_gradings.csv` "IVD label" = k. Patient id = int(new_file_name.split('_')[0]).
Modic is graded 0–3 → binarise as Modic > 0. Other pathology columns are 0/1. Pfirrmann 1–5.
Some rows may be missing/NaN → treat as unknown (masked in losses/metrics).

---------------------------------------------------------------------------------------------------
## 2. Pre-processing (`spinemtl/data/preprocess.py`, CLI `tools/preprocess.py`)

For every patient that has a `<id>_t2.mha` series (T2 = reference sequence):
1. Read T2 image + mask with SimpleITK. Read T1 image if it exists (8 patients have none).
2. Re-orient T2 image and mask to LPS: `sitk.DICOMOrient(img, "LPS")`. After this, numpy array
   `sitk.GetArrayFromImage` has axes [k, j, i] = [I→S, A→P, R→L]. The SAGITTAL slice index is i (last axis).
3. Resample the T2 volume so that in-plane spacing (j and k axes) is 0.6 mm; keep the native i spacing.
   Image: linear interpolation; mask: nearest neighbour. Build the reference grid explicitly
   (same origin and direction as the re-oriented T2, spacing (sx, 0.6, 0.6), size = ceil(extent/spacing)).
4. Resample T1 (re-oriented to LPS) onto exactly this T2 reference grid in physical space (linear, default 0).
   No registration beyond physical-space resampling. If no T1: zeros and `has_t1=false`.
5. Convert to arrays shaped (n_sag, H, W) with H = k axis flipped so that row 0 is SUPERIOR (cranial),
   W = j axis (anterior→posterior). Then centre-pad / centre-crop every slice to a 512×512 canvas
   (pad value = min of the volume for images, 0 for masks). Record the pad/crop offsets in meta.
6. Intensity normalisation PER VOLUME (separately for T2 and T1): clip at the 0.5th and 99.5th percentiles
   of the volume's voxels, then z-score (mean/std of the clipped volume). Store float16.
7. Save per series (`data/processed/series/`):
   - `<id>_img.npy`  float16, shape (n_sag, 2, 512, 512), channel 0 = T2, channel 1 = T1 (zeros if absent)
   - `<id>_msk.npy`  uint16,  shape (n_sag, 512, 512), original SPIDER label values (0/1..99/100/201..)
   - `<id>_meta.json`: spacing_mm [sx, 0.6, 0.6] in (i, row, col) order, n_sag, has_t1, manufacturer,
     field_strength, subset, offsets, original size, disc labels present.
   Also copy `overview.csv` and `radiological_gradings.csv` to `data/processed/`.
8. Parallelise over patients with `multiprocessing.Pool(workers)`; skip series already processed
   (resumable). Log one line per series. Write a QC PNG of the mid-sagittal slice with the IVD mask overlay
   for every series to `data/processed/qc/` (matplotlib optional — if not installed, skip QC silently).

---------------------------------------------------------------------------------------------------
## 3. Splits (`spinemtl/data/splits.py`, CLI `tools/make_splits.py`) → `data/splits.json`

- Consider patients that have a processed T2 series.
- `official`: test = patients whose T2 series has subset == "validation" in overview.csv (expected 39).
  The remaining patients are shuffled with `numpy.random.default_rng(seed)` (seed 42 by default) and the first
  `n_val` (27) become val, the rest train (expected 150). Print the counts.
- `fold0..fold4`: 5-fold patient-level CV over ALL patients (shuffled with the seed); fold k test = k-th chunk;
  from the remaining patients ~15% (rng) become val, the rest train.
- Assert train/val/test are pairwise disjoint for every split; raise otherwise. Store ids as ints.

---------------------------------------------------------------------------------------------------
## 4. Labels & dataset (`labels.py`, `dataset.py`, `augment.py`)

### Targets (`labels.py`)
- `seg_target: ivd` → classes {0 bg, 1 disc} where disc = label ≥ 200.
- `seg_target: anatomy` → {0 bg, 1 vertebra (1..99), 2 disc (≥200), 3 canal (100)}.
- `disc_class(seg_target)` returns the class index of "disc" (1 or 2): all disc-related logic (pooling
  probability, metrics, regions) uses that channel.
- Instance map per slice: value k for disc 200+k, else 0.
- Per-disc clinical labels from the gradings CSV keyed by (patient, k):
  path[7] in order (modic, up_endplate, low_endplate, spondylolisthesis, herniation, narrowing, bulging),
  pfirrmann ∈ {1..5} or -1, level = k-1 if 1 ≤ k ≤ n_levels (7) else -1. Missing → -1 (masked).
- Positive weights for BCE: computed from the TRAIN patients' discs (neg/pos, clamp to [1, 50]).

### SliceDataset (training / validation)
- Items = (series, sagittal index) for the split's patients. Include every slice containing ≥1 disc voxel,
  plus a random `empty_ratio` (0.05) fraction of disc-free slices (fixed with the seed at construction).
- Input x: 6 channels, 2.5D context ±1 slice (edge-replicate): [T2(s-1), T2(s), T2(s+1), T1(s-1), T1(s), T1(s+1)]
  (with `data.context: 0` → 2 channels; with `data.channels: [t2]` → T2 only).
- Modality dropout (train only): with prob `modality_dropout` (0.3) set the T1 channels to 0. Series without T1
  always have zeros there.
- Returns dict: x (C,H,W) float32, seg (H,W) long, inst (H,W) long, plus padded per-disc tensors for up to
  `max_discs` (10) discs present in the slice, ordered top→bottom by centroid row:
  disc_ids (D,) long (k or 0 padding), path (D,7) float (-1 unknown), pfirr (D,) long (-1), level (D,) long (-1),
  disc_valid (D,) bool; and meta (patient id, series id, slice index).
- Augment (train only, `augment.py`, torch-based, same affine for image and all label maps; nearest for labels):
  rotation ±15°, isotropic scale 0.85–1.2, shift ±8% of size; then per-channel gamma 0.7–1.5 applied after
  min–max mapping the channel to [0,1] and mapping back; additive Gaussian noise σ=0.03. Recompute which discs
  remain visible after the affine (drop discs with < 20 px).
- Keep memory low: memory-map npy files (`np.load(..., mmap_mode='r')`), cache open arrays per worker.

---------------------------------------------------------------------------------------------------
## 5. Model

### 5.1 SpineResUNet (`resenc_unet.py`, `blocks.py`, `saa.py`)
- 6 encoder stages, widths [32, 64, 128, 256, 320, 320], residual blocks per stage [1, 2, 3, 4, 4, 4].
  Residual block: conv3×3–InstanceNorm(affine)–LeakyReLU(0.01)–conv3×3–IN, + identity (1×1 conv if needed),
  then LeakyReLU. Stage s>0 starts with a stride-2 conv3×3 down-sampling. Optional dropout (0.1) in the last two
  stages.
- Spine-Axis Attention (SAA) inserted after the blocks of the stages listed in `saa_stages` ([4, 5]):
  X' = X + γ_h · MHSA_H(DW(X) + X);  X'' = X' + γ_w · MHSA_W(X')
  where MHSA_H = multi-head self-attention along the H axis independently for every column (sequence length H,
  batch B·W), MHSA_W along W for every row; DW = depth-wise 3×3 conv (position encoding); pre-norm LayerNorm
  over channels; γ_h, γ_w learnable per-channel layer scale initialised to 1e-4. Heads = `saa_heads` (4).
- Decoder: 5 levels mirroring the encoder: transposed conv 2×2 stride 2 → concat skip → 1 residual block.
  Decoder feature names: `b` (bottleneck, 1/32), `d4` (1/16), `d3` (1/8), `d2` (1/4), `d1` (1/2), `d0` (1/1).
  (Input 512 → bottleneck 16×16.)
- Heads: main seg logits (n_classes) from d0; deep-supervision logits from d1, d2, d3 (1/2, 1/4, 1/8);
  boundary logit (1 ch) from d0. `forward(x)` returns dict {logits, ds: [l1,l2,l3], boundary, feats: {...}}.
- ~29 M parameters with the default widths (print the count at start of training).

### 5.2 Disc regions (`regions.py`)
- From ground truth: instance map → list of discs per slice (k ids).
- From prediction: p̂ = softmax(logits)[disc_class]; binary = p̂ > 0.5; connected components (scipy.ndimage.label
  on CPU, 8-connectivity) keeping components ≥ 20 px; order top→bottom by centroid row; at most max_discs.
  Match each predicted component to the GT disc with the largest overlap (for training supervision in S3 and for
  oracle/e2e comparison); unmatched predicted components get labels -1 (ignored in losses).
- Core R_k = region dilated by `core_dilate` (2 px); ring Q_k = dilate(R_k, `ring_px` = 12 px) \ R_k.
  Dilation via max-pool on the GPU (`F.max_pool2d` with kernel 2r+1).

### 5.3 DiscFormer (`disc_former.py`)
- Inputs: feature maps at scales `disc.scales` = [d1, d2, d3, b], soft weights per disc, ring masks per disc,
  disc centroids.
- Pooling per scale ℓ (masks resized to the scale with area interpolation):
  c_k = Σ w_k F / (Σ w_k + ε);  q_k = Σ 1[Q_k] F / (Σ 1[Q_k] + ε).
  Hard pooling: w_k = 1[R_k]. Soft pooling: w_k = p̂ · 1[dilate(R_k, core_dilate)]  (p̂ NOT detached → grading
  gradients reach the segmentation logits).
- Token t_k = MLP(concat_ℓ[c_k, q_k]) + φ(centroid_k), φ = small MLP on normalised (row, col).
  `use_ring=false` → drop q_k. Append a global token = MLP(GAP(b)).
- 2-layer TransformerEncoder (d=256, 4 heads, pre-norm, dropout 0.1) with key-padding mask; `relational=false`
  → skip the transformer (tokens pass through an MLP instead).
- Heads on each disc token: pathology (7 logits), Pfirrmann CORN (4 logits), level (n_levels = 7 logits).

### 5.4 Disc-Token Feedback, DTF (`refine.py`)
- E(x) = Σ_k m̃_k(x) · W t̃_k (W: Linear 256 → C_d0, m̃_k = soft region of disc k at full resolution:
  p̂ · 1[dilate(R_k, core_dilate)], normalised so overlapping discs sum ≤ 1).
- F' = F + σ(g([F, E])) ⊙ h([F, E]); g, h = conv3×3–IN–LeakyReLU–conv3×3. Refined logits = 1×1 conv on F'.
- Training: regions come from GT with prob 0.5 and from prediction otherwise (`train.refine_pred_p` = 0.5
  is the probability of using predicted regions). Inference: predicted regions ONLY (assert in code: no GT tensor
  is passed at inference).
- `model.refine=false` → no DTF (coarse logits are the output). `model.dtf_zero=true` → E = 0 (capacity control).

### 5.5 Multi-task wrapper (`multitask.py`)
`SpineMTNet(cfg)` holds the backbone, DiscFormer (if `model.clinical`), DTF (if `model.refine`).
`forward(x, gt_regions=None, mode='train'|'infer', pooling='soft'|'hard')` returns dict with coarse logits, ds,
boundary, refined logits (if DTF), per-disc outputs (path, corn, level), the regions used, matched GT indices,
and the disc tokens (for S4). Provide `extract_tokens(...)` used by stage 4.

### 5.6 MIL aggregator (`aggregator.py`)
Gated attention MIL (Ilse et al. 2018): a_s = softmax_s(vᵀ(tanh(V h_s) ⊙ σ(U h_s))), z = Σ a_s h_s;
hidden 128, dropout 0.2; heads: path 7, CORN 4, level 7. Returns attention weights too.

---------------------------------------------------------------------------------------------------
## 6. Losses (`losses/`)

- Segmentation (applied to coarse logits, refined logits if DTF, and deep-supervision outputs):
  L = Dice (soft, mean over foreground classes) + CE weighted per pixel by w = 1 + w0·exp(−d²/(2σ²)),
  d = distance (px) to the GT class boundary, w0 = 5, σ = 6 (compute d with scipy distance_transform_edt in the
  dataset or a cheap max-pool approximation on GPU — document the choice).
  Deep supervision weights [0.5, 0.25, 0.125] on resized targets (nearest). Boundary head: BCE against the
  morphological gradient of the GT disc mask (3×3), weight 0.5. If DTF: refined weight 1.0, coarse weight 0.5;
  else coarse weight 1.0.
- Pathology: BCE with logits, per-label pos_weight from train prevalence, masked by label ≥ 0.
- Pfirrmann CORN (Shi et al. 2023): y ∈ {1..5}; for j = 1..4, task j uses samples with y > j−1 (i.e. y ≥ j)
  and target 1[y > j]; loss = mean BCE over valid (sample, task) pairs. Prediction: P(y > j) = Π_{i≤j} σ(f_i);
  grade = 1 + Σ_j 1[P(y>j) > 0.5]; expected grade = 1 + Σ_j P(y>j).
- Level: CE with label smoothing 0.05, ignore -1.
- Task weighting (`weighting.py`): homoscedastic uncertainty L = Σ_i exp(−s_i) L_i + s_i, s_i learnable,
  clamped to [−2, 2] before use; or fixed weights (`loss.weighting: fixed`, weights seg 1, pathology 0.5,
  pfirrmann 0.5, level 0.2). Clinical ramp-up in S3: clinical terms multiplied by ρ(e) = min(1, e/10).
  Log each task loss and each s_i to history.csv.

---------------------------------------------------------------------------------------------------
## 7. Training (`engine/trainer.py`, CLI `tools/train.py`)

General: AdamW (lr, weight_decay from config), linear warm-up 5 epochs then cosine decay to
`min_lr_ratio`×lr (0.01), AMP (torch.autocast + GradScaler, bf16/fp16 per GPU), grad clip 1.0, seed 42,
deterministic data order per epoch. Early stopping on the monitored validation score with `patience`.
Validation each epoch on the val split (2D slice-level Dice of the disc class over all val slices + clinical
metrics on val discs with GT regions). Outputs in `runs/<experiment>/`: config.json (resolved), log.txt,
history.csv (one row per epoch), best.pt (model state + config + epoch + score), last.pt (for resume).
Resume automatically from last.pt if present (needed because Slurm jobs have time limits).
`train.init_from: <path to best.pt>` loads weights (strict=False; log missing/unexpected keys).

Stages (each its own config overriding base.yaml):
- S1 `stage1_seg`: backbone (+heads for seg) only; clinical off; epochs 100, patience 25, lr 1e-4, bs 4,
  monitor = val disc Dice.
- S2 `stage2_clinical`: init from S1; backbone FROZEN (no grads, eval-mode norms); DiscFormer + heads trained on
  GT regions with hard pooling; epochs 40, patience 10, lr 3e-4, bs 4; monitor clinical_score =
  mean(mean AUROC over labels with both classes present, max(QWK, 0), level accuracy).
- S3 `stage3_joint`: init from S2; everything trainable, backbone lr × 0.1 (param groups); soft pooling; DTF on;
  uncertainty weighting; clinical ramp-up 10 epochs; epochs 60, patience 20, bs 3; monitor composite =
  0.5·val disc Dice + 0.5·clinical_score.
- S4 `stage4_aggregate` (`engine/aggregate.py`): load S3 best; freeze everything; extract per-slice disc tokens
  for every disc of every series (train: 1 clean + 2 augmented passes; val: clean) using GT regions, group them
  per (series, disc k) into bags; train the MIL aggregator: epochs 150, patience 25, lr 1e-3, wd 0.01,
  64 bags/batch, slice-drop 0.3 (randomly drop 30% of a bag's slices, keep ≥1); monitor val clinical_score.
  Save the aggregator inside runs/<exp>_s4/best.pt together with the S3 weights (self-contained checkpoint).
- Single-task control `baseline_seg_only`: like S1 but its own experiment name; epochs 160, patience 25.

---------------------------------------------------------------------------------------------------
## 8. Config system (`config.py`)

- YAML files; `configs/<stage>.yaml` may contain `_base_: base.yaml` and is deep-merged onto it.
- CLI `--set a.b.c=value` overrides (value parsed with yaml.safe_load, so `[t2]`, `false`, `0.3` work).
- base.yaml keys (defaults): experiment, output_dir: runs, seed: 42, device: auto,
  data: {root: data/processed, splits_json: data/splits.json, split: official, seg_target: ivd, channels: [t2, t1],
  context: 1, modality_dropout: 0.3, empty_ratio: 0.05, max_discs: 10, n_levels: 7, batch_size: 4,
  num_workers: 4, aug: {rot_deg: 15, scale: [0.85, 1.2], shift: 0.08, gamma: [0.7, 1.5], noise_std: 0.03}},
  model: {widths: [32,64,128,256,320,320], blocks: [1,2,3,4,4,4], saa_stages: [4,5], saa_heads: 4, dropout: 0.1,
  deep_supervision: true, boundary_head: true, clinical: true, refine: true, dtf_zero: false, core_dilate: 2,
  ring_px: 12, disc: {dim: 256, depth: 2, heads: 4, scales: [d1, d2, d3, b], use_ring: true, relational: true}},
  loss: {dice_w: 1.0, ce_w: 1.0, boundary_w0: 5.0, boundary_sigma: 6.0, boundary_head_w: 0.5, coarse_w: 0.5,
  ds_weights: [0.5, 0.25, 0.125], weighting: uncertainty, s_max: 2.0, fixed_weights: {...},
  level_label_smoothing: 0.05}, train: {stage, epochs, lr, weight_decay: 1e-4, backbone_lr_mult: 0.1,
  warmup_epochs: 5, min_lr_ratio: 0.01, amp: true, grad_clip: 1.0, init_from: null, clinical_rampup_epochs: 10,
  refine_pred_p: 0.5, soft_pool: true, monitor, patience}, aggregate: {aug_passes: 2, epochs: 150, lr: 1e-3,
  weight_decay: 0.01, batch_bags: 64, slice_drop: 0.3, hidden: 128, dropout: 0.2, patience: 25}.
- `debug_cpu.yaml`: widths [8,16,16,32,32,32], blocks [1,1,1,1,1,1], disc.dim 32, epochs 1, batch 2, num_workers 0,
  aggregate.epochs 2, amp false.

---------------------------------------------------------------------------------------------------
## 9. Experiment runner (`tools/run_experiment.py`)

`python3 tools/run_experiment.py --name full` runs, in order and resumably (skip a stage whose
`runs/<name>_sX/DONE` marker exists; write the marker when a stage finishes):
  `<name>_s1` (stage1, extra --set), `<name>_s2` (stage2, init_from = <name>_s1/best.pt),
  `<name>_s3` (stage3, init_from = <name>_s2/best.pt), `<name>_s4` (stage4, from <name>_s3/best.pt),
  then evaluation of `<name>_s4/best.pt` (refined) and with `--no_refine` (coarse).
`--set` overrides are passed to every stage (e.g. `--name anatomy --set data.seg_target=anatomy`).
`--baseline` runs the single-task control (`baseline_seg_only`) + evaluation instead.
Each stage is run in-process (import and call), logging to stdout and runs/<exp>/log.txt.

---------------------------------------------------------------------------------------------------
## 10. Evaluation (`engine/evaluator.py`, `metrics.py`, CLI `tools/evaluate.py`)

`python3 tools/evaluate.py --ckpt runs/full_s4/best.pt [--split official] [--no_refine]` →
writes `runs/<exp>/eval_t2[_coarse]/`:
1. For val and test series: predict every sagittal slice (2.5D input, batch), argmax → disc mask (disc class),
   stack into a 3D volume (n_sag, 512, 512) with spacing (sx, 0.6, 0.6) mm.
2. Segmentation metrics per series (binary disc vs. GT disc ≥ 200): Dice, HD95 (mm) and ASSD (mm) from surface
   voxels with anisotropic spacing (scipy.ndimage.distance_transform_edt with `sampling`), instance Dice
   (3D connected components of the prediction; match each GT disc to the component with max overlap; Dice of the
   pair; unmatched GT disc = 0; mean over GT discs), detection rate (fraction of GT discs overlapped by any
   predicted voxel). Empty prediction → HD95 = ASSD = NaN, Dice = 0. Per-disc Dice (GT disc k vs. prediction
   restricted to the GT disc's dilated bounding box) with its Pfirrmann grade.
3. Clinical (per disc): oracle = tokens from GT regions; e2e = tokens from predicted 3D components linked across
   slices (a predicted 3D component = one disc; matched to GT disc by max overlap for scoring). MIL aggregator
   gives disc-level predictions. Thresholds per pathology tuned on VAL (Youden J on oracle), applied to test.
   Metrics: AUROC, AUPRC (sklearn; NaN if one class only, excluded from means), F1, mean AUROC; Pfirrmann QWK
   (`cohen_kappa_score(weights='quadratic')`), accuracy, MAE; level accuracy.
4. Patient-level bootstrap (2000 resamples, seed 0) 95% CI for mean test Dice.
5. Files: `test_summary.json`, `val_summary.json`, `test_segmentation_per_series.csv`
   (series_id, patient_id, manufacturer, field_strength, dice_ivd, hd95_ivd, assd_ivd, ivd_instance_dice,
   ivd_detected), `test_segmentation_per_disc.csv` (series_id, patient_id, disc, dice, pfirrmann, voxels),
   `test_discs_oracle.csv`, `test_discs_e2e.csv`. Print a short summary at the end.
6. `tools/compare.py` (add it): given two eval dirs, print paired Wilcoxon p-value on per-series Dice and the
   mean difference (used for full vs. anatomy).

---------------------------------------------------------------------------------------------------
## 11. Slurm (`slurm/`) — PARAM Shakti conventions

- Cluster quirks: `python` is 2.7 → always `python3`; jobs must be submitted from `$SCRATCH`; compute nodes have
  NO internet (everything is installed / downloaded on the login node first); venv, not conda.
- `env.sh`: `set -euo pipefail`; placeholder `module load` lines (commented, with a note to fill in from
  `module avail`); `source "$SCRATCH/lumbar/venv/bin/activate"`; `cd "$SCRATCH/lumbar/code"`;
  export `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, `PYTHONUNBUFFERED=1`.
- `01_preprocess.sbatch`: `#SBATCH --job-name=lumbar-prep --partition=cpu --nodes=1 --ntasks=1
  --cpus-per-task=16 --time=04:00:00 --output=$SCRATCH/lumbar/logs/%x-%j.out --error=...%x-%j.err`
  (output paths must be literal; use a relative `logs/` path and document `cd $SCRATCH/lumbar` before sbatch);
  runs preprocess (workers = $SLURM_CPUS_PER_TASK) then make_splits.
- `10_experiment.sbatch`: `--partition=gpu --gres=gpu:1 --cpus-per-task=8 --time=48:00:00 --mem=48G`;
  reads `NAME` and `EXTRA` env vars (`sbatch --export=ALL,NAME=anatomy,EXTRA="data.seg_target=anatomy"`);
  prints `nvidia-smi`, python/torch versions; runs `python3 tools/run_experiment.py --name "$NAME" ${EXTRA:+--set $EXTRA}`.
  Because runs are resumable, re-submitting continues after a time-limit kill.
- `submit_full_and_anatomy.sh`: submits `NAME=full` and `NAME=anatomy EXTRA=data.seg_target=anatomy`
  (and optionally `--baseline`), printing job ids.
- Partition names/time limits differ per cluster: put them at the top of each sbatch with a clear `# EDIT` comment.

---------------------------------------------------------------------------------------------------
## 12. Synthetic data + smoke test

- `tools/make_synthetic.py --out <dir> --n 6`: writes a fake SPIDER-like raw folder: 6 patients with `<id>_t2.mha`
  and `<id>_t1.mha` (+ masks), small volumes (e.g. 6 sagittal slices × 96 × 80 voxels, spacing (3.0, 0.9, 0.9) mm,
  deliberately NOT in LPS orientation for half of them, e.g. direction flipped), with 5 stacked ellipsoid "discs"
  labelled 201..205, a few vertebra blocks (labels 1..6) and a canal (100); `overview.csv` with subset
  training/validation (2 validation patients), Manufacturer, MagneticFieldStrength; `radiological_gradings.csv`
  with random valid grades. One patient without T1.
- `tests/test_smoke.py` (pytest, CPU, debug_cpu.yaml, canvas 128 via a config option `data.canvas`, n_val 1):
  make_synthetic → preprocess → make_splits → run_experiment `--name smoke` (S1..S4 + eval) and
  `--name smoke_anat --set data.seg_target=anatomy`; assert files exist and metrics are finite numbers.
  Also unit tests: LPS re-orientation gives sagittal slices along the last axis; CORN decoding; splits disjoint;
  DTF at inference refuses GT regions.
- Add `data.canvas` (default 512) and `splits.n_val` (default 27) config/CLI options for this purpose.

---------------------------------------------------------------------------------------------------
## 13. Definition of done
- `python3 -m pytest -q tests/test_smoke.py` passes on CPU in this workspace.
- `python3 tools/train.py --help`, `tools/evaluate.py --help`, `tools/run_experiment.py --help` work.
- No TODO stubs in code paths used by S1–S4/eval. Clear log messages. README_HPC.md stub present.
