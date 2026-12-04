# SpineUni — a Uni-Hema-style unified model for lumbar spine MRI (spec v2)

This extends the existing repository (read `SPEC.md` first; everything there stays valid and the existing
SpineMTNet path must keep working unchanged as the comparison baseline). SpineUni adds one unified model that,
from the same T2+T1 sagittal input, performs four task families on the SPIDER data:

| Task | Output | Supervision available in SPIDER |
|---|---|---|
| Segmentation | dense masks: discs (and, with `seg_target=anatomy`, vertebrae + canal) | 3D masks |
| Detection | per-slice boxes + class for every disc, vertebra and the canal | derived from instance masks |
| Classification | per disc: 7 pathologies, Pfirrmann grade (ordinal), level | radiological_gradings.csv |
| Report | a short structured text report per series | **templated** from the gradings (SPIDER has no free-text reports) |

It is inspired by Uni-Hema (Rehman et al., CVPR 2026): one image backbone, a text path that conditions the decoder
on the task, a query-based "former" decoder that turns object queries into masks, boxes and labels, and sequential
training stages with selective freezing. Write all code from scratch.

---------------------------------------------------------------------------------------------------
## 1. Design principles (why this should improve segmentation where SpineMTNet did not)

The previous study found:
(a) grading-aware SOFT pooling (weights = predicted disc probability) let over-fitting grading heads reshape the
    mask and collapse segmentation; hard pooling / detached heads were stable;
(b) the gain from grading supervision on Dice was ~0; nnU-Net 2D (0.875) beat every in-house model (≤0.870) thanks
    to its training recipe (long schedule, strong augmentation, test-time mirroring), not architecture;
(c) 2.5D context helped clearly (2D single slice −0.021 Dice).

Therefore SpineUni:
1. Keeps the dense SpineResUNet segmentation path as the primary mask output and trains it with an
   nnU-Net-strength recipe (§6) — this is the main lever for Dice.
2. Never lets auxiliary losses flow back through mask weights: all mask-conditioned attention uses
   **detached, thresholded** masks (Mask2Former-style masked attention). Auxiliary gradients reach the backbone only
   through feature maps, scaled by a gradient multiplier `aux_grad_scale` (default 0.1).
3. Adds a query mask head whose per-instance masks are FUSED with the dense head at inference (§4.5); the fusion is
   only used if it improves validation Dice (config flag, decided on validation, never on test).
4. Uses a 5-slice context (±2) by default (`data.context: 2`, 10 input channels), configurable.

---------------------------------------------------------------------------------------------------
## 2. New files (add; do not break existing ones)

```
spinemtl/models/spineuni/__init__.py
spinemtl/models/spineuni/text.py          # task/prompt encoder (frozen T5-small, or learned embeddings fallback)
spinemtl/models/spineuni/pixel_decoder.py # multi-scale features from the SpineResUNet decoder + positional enc.
spinemtl/models/spineuni/former.py        # SpineFormer: query decoder with masked attention + text cross-attn
spinemtl/models/spineuni/heads.py         # class/box/mask heads, disc grading heads, report decoder
spinemtl/models/spineuni/model.py         # SpineUni wrapper (dense seg + former + report)
spinemtl/models/spineuni/matcher.py       # Hungarian matching (scipy.optimize.linear_sum_assignment)
spinemtl/losses/uni.py                    # set-prediction losses (class, box L1 + GIoU, mask BCE + Dice), report CE
spinemtl/data/objects.py                  # per-slice object targets: boxes, classes, instance masks, disc labels
spinemtl/data/report.py                   # deterministic report template + parser (text <-> structured fields)
spinemtl/engine/uni_trainer.py            # staged training for SpineUni
spinemtl/engine/uni_evaluator.py          # evaluation of all four task families
configs/uni_base.yaml  configs/uni_s1_seg.yaml  configs/uni_s2_det.yaml  configs/uni_s3_cls.yaml
configs/uni_s4_report.yaml  configs/uni_s5_joint.yaml  configs/uni_s6_mil.yaml  configs/uni_debug_cpu.yaml
tools/run_uni.py                          # runs all SpineUni stages + evaluation, resumable (like run_experiment.py)
tools/fetch_text_model.py                 # downloads t5-small into data/hf_cache on the LOGIN node (internet)
slurm/20_spineuni.sbatch  slurm/submit_spineuni.sh
tests/test_spineuni.py                    # synthetic end-to-end test on CPU (uses learned-embedding text fallback)
```
`requirements.txt`: add `transformers>=4.40` and `sentencepiece` (only needed for the T5 text path).

---------------------------------------------------------------------------------------------------
## 3. Data additions

### 3.1 Objects per slice (`objects.py`, used by the dataset when `model.name == spineuni`)
From the instance mask of a 2D slice (after augmentation):
- classes: 0 = disc (labels ≥ 200), 1 = vertebra (1..99, each vertebra id is one instance), 2 = canal (100).
- For each instance with ≥ 20 px: binary mask (H, W), box (cx, cy, w, h) normalised to [0,1], class id, and for
  discs the disc index k plus clinical labels (path[7], pfirr, level) exactly as in `labels.py`.
- At most `max_objects` (24) instances per slice; pad and return a `valid` mask. Ordered top→bottom by centroid row.

### 3.2 Report template (`report.py`)
Per series (3D), one report built from the reference gradings, discs in ascending k:
```
"Disc 1: Pfirrmann grade 4. Modic change. Upper endplate change. Disc narrowing. Disc bulging. No herniation. No spondylolisthesis.
 Disc 2: Pfirrmann grade 3. No Modic change. ..."
```
Exact vocabulary: for each disc, the sentence "Disc {k}: Pfirrmann grade {g}." followed by, in fixed order, for each of
the 7 pathologies either the positive phrase or the negative phrase:
modic → "Modic change." / "No Modic change."; up_endplate → "Upper endplate change." / "No upper endplate change.";
low_endplate → "Lower endplate change." / "No lower endplate change."; spondylolisthesis → "Spondylolisthesis." /
"No spondylolisthesis."; herniation → "Disc herniation." / "No herniation."; narrowing → "Disc narrowing." /
"No disc narrowing."; bulging → "Disc bulging." / "No disc bulging.". Unknown values are omitted.
Provide `build_report(fields)` and `parse_report(text) -> fields` (round-trip tested).
Tokenisation: a small word-level vocabulary built from the template (all words + digits 1–9 + <bos>, <eos>, <pad>,
<sep>); store it in `report.py` as a constant (deterministic, no external tokenizer needed).
The paper must state clearly that reports are generated from a template of the gradings (structured reporting),
not free text — keep this sentence in the README.

---------------------------------------------------------------------------------------------------
## 4. Model (`spinemtl/models/spineuni/`)

### 4.1 Image backbone + dense segmentation
Reuse `SpineResUNet` (same widths/blocks/SAA as SPEC.md) with input channels = 2·(2·context+1). Dense head outputs
the segmentation logits (bg/disc, or 4-class anatomy), deep supervision and boundary head as before.

### 4.2 Pixel decoder (`pixel_decoder.py`)
Take decoder features d3 (1/8), d2 (1/4), d1 (1/2) and d0 (1/1); project each to D = 256 with 1×1 conv + GroupNorm;
add 2D sine positional encodings. Mask features = projection of d1 (1/2 resolution) — per-query masks are predicted at
1/2 resolution and upsampled ×2. Multi-scale memory for the transformer = [d3, d2, d1] (round-robin over layers).

### 4.3 Text path (`text.py`)
- Task prompts (fixed strings): "segment the intervertebral discs, vertebrae and spinal canal",
  "detect every disc and vertebra", "grade the degeneration of every intervertebral disc",
  "write a structured report of the lumbar spine".
- `text.encoder: t5` → frozen `t5-small` encoder (HuggingFace, loaded from `data/hf_cache`, `local_files_only=True`;
  never download at runtime); mean-pooled token states → Linear → D. Encodings are computed once and cached.
- `text.encoder: learned` (default for tests and fallback when the cache is missing) → one learned embedding per task.
- Output: per-task text tokens (T × D) used by the former (cross-attention) and a task embedding added to queries.

### 4.4 SpineFormer (`former.py`) — query decoder
- Q = `num_queries` (32) learned object queries (content + positional), plus the task embedding.
- `former.layers` (6) decoder layers, each: masked cross-attention to one pixel-memory level (attention mask from the
  previous layer's predicted masks, **detached** and thresholded at 0.5, resized to the memory level; if a query's mask
  is empty, attend everywhere), then cross-attention to the text tokens (text-guided refinement), then self-attention
  among queries, then FFN; pre-norm, dropout 0.0.
- Prediction after every layer (auxiliary losses): class logits (3 classes + no-object), box (sigmoid cx,cy,w,h, MLP),
  mask logits = einsum(query_embed, mask_features).
- Disc grading heads on each query embedding (used only for queries matched to discs): 7 pathology logits, 4 CORN
  logits, level logits (n_levels).
- Gradient isolation: the memory features fed to the former pass through `GradScale(aux_grad_scale)`
  (identity forward, gradient × aux_grad_scale backward). `aux_grad_scale: 0.0` = fully detached former.

### 4.5 Dense–query fusion (inference only)
Optional (`model.fusion: none | max | avg`): build a disc probability map from the query masks of queries classified
as "disc" with score > 0.5 (pixel-wise max over those queries, sigmoid), and combine with the dense disc probability
(`max` or `avg`). The evaluator reports dense, query-only and fused Dice on VALIDATION; `fusion` for the test
evaluation is chosen as the best on validation (written into the eval summary).

### 4.6 Report decoder (`heads.py`)
A small autoregressive transformer decoder (3 layers, D=256, 8 heads) over the template vocabulary, cross-attending to
[text tokens of the report task ; disc query embeddings of the slice-level discs aggregated per series (see §6 S6)].
Greedy decoding at inference, max length 256 tokens. Trained with teacher forcing and CE (ignore <pad>).

### 4.7 Disc-level aggregation
Reuse the gated-attention MIL aggregator from SPEC.md on the **disc query embeddings** of all slices that cross a disc
(linked by the matched GT disc k in training and by 3D connected components of the predicted mask at inference), giving
disc-level pathology/Pfirrmann/level predictions. The report decoder in S6 uses the MIL-aggregated disc embeddings.

---------------------------------------------------------------------------------------------------
## 5. Losses (`losses/uni.py`)

- Dense segmentation: unchanged (Dice + boundary-weighted CE, deep supervision, boundary head).
- Hungarian matching per image between predictions and objects with cost
  = 2·focal-free class cost (−p(class)) + 5·L1(box) + 2·(1−GIoU) + 5·mask BCE + 5·mask Dice (mask costs on
  `num_points` = 12544 uniformly sampled points or on a 1/4-res grid; choose and document).
- Set losses on matched pairs (every decoder layer, deep supervision): CE for class (no-object weight 0.1),
  box L1 (×5) + GIoU (×2), mask BCE (×5) + Dice (×5).
- Grading losses on queries matched to discs with known labels: BCE (pos_weight), CORN, level CE (as in SPEC.md).
- Report: token CE.
- Total = seg + λ_det·set + λ_cls·grading + λ_rep·report, λ fixed (1.0, 0.5, 0.2) — **no uncertainty weighting**
  (it amplified over-fitting heads previously). λ's are config keys.

---------------------------------------------------------------------------------------------------
## 6. Training stages (Uni-Hema-style sequential, `engine/uni_trainer.py`, `tools/run_uni.py`)

General recipe (applies to S1 and S5, the stages that update the dense segmentation path):
- Fixed iteration budget per epoch: `iters_per_epoch` (250) samples drawn with replacement (disc-containing slices
  oversampled ×2 relative to empty ones); epochs = 300 for S1 (nnU-Net-like long schedule) with early stopping
  patience 50 on validation Dice, evaluated every `val_every` (5) epochs.
- Optimiser: SGD Nesterov momentum 0.99, lr 1e-2, poly decay (1 − e/E)^0.9, weight decay 3e-5
  (`optim.name: sgd|adamw`, default sgd for S1/S5, adamw lr 1e-4 for heads-only stages).
- Augmentation (train): existing affine + gamma + noise, plus: Gaussian blur (σ 0.5–1.0, p 0.2), brightness ×[0.75,1.25]
  (p 0.15), contrast ×[0.75,1.25] (p 0.15), low-resolution simulation (down ×[1,2] then up, p 0.25), anterior–posterior
  mirroring (flip W, p 0.5). All label maps/boxes transformed consistently.
- Test-time augmentation: average of original and W-flipped predictions (`eval.tta: true`).

Stages:
- **S1 seg** — dense SpineResUNet only (former, text, report off), recipe above. Monitor val Dice.
- **S2 det** — init S1; backbone frozen; train pixel decoder + SpineFormer (class/box/mask) + text projection with the set
  losses; adamw lr 1e-4, 60 epochs, patience 15; monitor val disc AP50 (or set-loss if AP not computable).
- **S3 cls** — init S2; backbone + pixel decoder frozen; train former grading heads (and former layers with lr ×0.1);
  adamw 1e-4, 40 epochs, patience 10; monitor clinical_score (as SPEC.md).
- **S4 report** — init S3; everything frozen except the report decoder; per-slice disc queries are mean-pooled per disc
  for this stage; adamw 3e-4, 30 epochs; monitor val report field accuracy.
- **S5 joint** — init S4; all modules trainable; backbone with the SGD recipe at lr 1e-3 (poly), others adamw 5e-5;
  aux_grad_scale 0.1; 100 epochs × 250 iters, patience 30; monitor composite = 0.5·val Dice + 0.5·clinical_score.
- **S6 mil+report** — init S5; freeze all; extract disc query embeddings per slice for every disc (train: clean + 2 aug
  passes) → train MIL aggregator (as SPEC.md) and fine-tune the report decoder on MIL-aggregated disc embeddings;
  monitor val clinical_score + report field accuracy.
Each stage writes runs/<name>_uniK/{best.pt,last.pt,history.csv,log.txt,config.json,DONE}; resumable.

Also provide `--seg_only` in `run_uni.py`: runs only S1 with the new recipe = the **single-task control with the same
recipe** (required for a fair comparison: improvements must be attributable to multi-task learning, not the recipe).

---------------------------------------------------------------------------------------------------
## 7. Evaluation (`engine/uni_evaluator.py`, `tools/evaluate.py --uni`)

On val and test (official split, T2), writing runs/<name>_uni6/eval_t2/:
- Segmentation (3D, as SPEC.md): dense, query-only, fused (fusion chosen on val); Dice, HD95, ASSD, instance Dice,
  detection rate; per-disc Dice with Pfirrmann; per-series CSV.
- Detection (2D, per slice): COCO-style AP50 and AP50:95 per class (disc, vertebra, canal) + mAP; 3D disc detection
  rate. Implement AP yourself (no pycocotools dependency): greedy matching by IoU, 101-point interpolation.
- Classification (disc-level via MIL): as SPEC.md (AUROC/AUPRC/F1, QWK/acc/MAE, level acc), oracle and e2e.
- Report: field-level accuracy (parse generated vs reference: per-disc Pfirrmann exact, per-pathology accuracy, macro
  over fields), exact-report match rate, BLEU-4 and ROUGE-L (implement simply; no external metric packages).
- Summary JSON with all metrics + the chosen fusion; `tools/compare.py` works on these eval dirs too.

---------------------------------------------------------------------------------------------------
## 8. Slurm and text model

- `tools/fetch_text_model.py` (login node, internet): `AutoTokenizer/T5EncoderModel.from_pretrained("t5-small",
  cache_dir="data/hf_cache")`, then verify loading with `local_files_only=True`.
- `slurm/20_spineuni.sbatch`: like 10_experiment.sbatch but runs `tools/run_uni.py --name "$NAME" ${EXTRA:+--set $EXTRA}
  ${SEGONLY:+--seg_only}`; exports `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=data/hf_cache`.
- `slurm/submit_spineuni.sh`: submits (1) `NAME=uni` (full SpineUni), (2) `NAME=uni_segonly SEGONLY=1`
  (same-recipe single-task control), (3) optionally `NAME=uni_notext EXTRA=text.encoder=learned`.

---------------------------------------------------------------------------------------------------
## 9. Tests (`tests/test_spineuni.py`, CPU, synthetic, uni_debug_cpu.yaml, learned text, canvas 128)
- report template round-trip (build → parse → identical fields);
- Hungarian matcher on a toy case; GIoU of identical boxes = 1; AP = 1 for perfect detections;
- masked attention uses detached masks (assert `requires_grad` false on the attention mask);
- end-to-end: synthetic → preprocess → splits → `run_uni.py --name smoke_uni` (all 6 stages, 1 epoch each,
  iters_per_epoch 4) → evaluation files exist, metrics finite; `--seg_only` run works;
- the existing `tests/test_smoke.py` still passes.

## 10. Definition of done
Both test files pass on CPU here; `--help` of new tools works; README_HPC.md gets a "SpineUni" section (how to fetch
t5-small on the login node, submit the three jobs, where results land), and states that reports are templated.
