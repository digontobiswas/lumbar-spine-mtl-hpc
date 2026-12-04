# Model card - SpineUni / SpineMTNet (research code)

**Not for clinical use.** Research prototype; no regulatory clearance; outputs must not inform patient care.

## Intended use
Research on sagittal lumbar spine MRI: intervertebral disc (IVD) segmentation, detection of discs / vertebrae / canal,
per-disc grading (Pfirrmann grade, Modic, endplate changes, spondylolisthesis, herniation, narrowing, bulging), disc level
and a templated structured report. Intended users: researchers comparing multi-task learning strategies.

## Data
SPIDER (Zenodo 10159290): 218 patients, T1/T2/T2-SPACE sagittal MRI with 3D vertebra / disc / canal masks and radiological
gradings. Official split (test = the 39 "validation" patients of the data release), 27 validation patients drawn with seed 42.
**Reports are generated from a template of the gradings (structured reporting), not free text** - SPIDER has no free-text
radiology reports; report metrics measure reproduction of the structured fields, not language understanding.
External validation hook: `tools/eval_external.py` (e.g. MRSpineSeg; user downloads it separately).

## Metrics (see `results/`)
3D Dice / HD95 / ASSD / instance Dice (segmentation), COCO-style AP (detection), AUROC / AUPRC / F1, QWK / accuracy / MAE and level
accuracy (classification), ECE / Brier (calibration), field accuracy / BLEU-4 / ROUGE-L (report), parameters / GMACs / latency
(efficiency), robustness to noise, bias field, ghosting and down-sampling, subgroup results (manufacturer, field strength, grade).
Bootstrap CIs are patient level (2000 resamples); paired tests are Holm-corrected.

## Limitations
Single public dataset, few scanners; labels from a single annotation protocol; Modic is binarised (>0); pathology labels are
imbalanced; Pfirrmann grading is ordinal and inter-rater variable; the templated report cannot express anything outside
the vocabulary; behaviour on other protocols, fields of view, paediatric, post-operative or severely deformed spines is
untested; T5 text prompts are optional (learned fallback) and their benefit is an ablation (`uni_notext`).

## Ethical considerations
SPIDER is de-identified research data under its own licence; follow it. No claim of fairness across demographic groups is made
(demographics are not used in the analysis).
