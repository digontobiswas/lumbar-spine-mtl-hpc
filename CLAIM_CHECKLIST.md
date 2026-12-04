# CLAIM 2024 checklist (Checklist for Artificial Intelligence in Medical Imaging) - mapping to this repository

Section-level mapping written from memory of the CLAIM 2024 structure; verify the item numbering against the published
checklist before submission. "Paper" entries are to be completed by the authors.

| CLAIM section | Item (summary) | Where addressed |
|---|---|---|
| Title / abstract | AI method, task, data, main result | Paper |
| Introduction | Clinical / scientific background, objectives | Paper |
| Study design | Prospective / retrospective; hypothesis | Retrospective, public data; ablation hypotheses = `configs/ablations_spineuni.yaml` |
| Data | Source, inclusion / exclusion | SPIDER (Zenodo 10159290); `SPEC.md` section 1; `MODEL_CARD.md` |
| Data | De-identification, ethics | SPIDER licence; `MODEL_CARD.md` |
| Data | Image acquisition parameters | Manufacturer / field strength in `overview.csv`, reported as subgroups (`results/subgroups.csv`) |
| Data | Pre-processing | `spinemtl/data/preprocess.py`, `SPEC.md` section 2 |
| Data | Reference standard, annotators | SPIDER masks / gradings; reports are TEMPLATED from gradings (`spinemtl/data/report.py`) |
| Data | Partitions, patient-level, no leakage | `spinemtl/data/splits.py` (disjointness asserted), official + 5-fold CV |
| Model | Architecture, code | `spinemtl/models/`, `SPEC*.md`; baselines in `spinemtl/models/baselines.py`, nnU-Net helpers `tools/nnunet_export.py` |
| Model | Software / hardware | `runs/<exp>/env.json` (pip freeze, git hash, hardware, seed) |
| Training | Initialisation, augmentation, loss, optimiser, schedule, stopping | `configs/*.yaml`, `spinemtl/engine/uni_trainer.py` |
| Training | Hyper-parameter selection on validation only | Stage monitors use validation; fusion chosen on validation (`eval_*/val_summary.json`) |
| Training | Reproducibility, seeds | `--seed`, `train.deterministic`, `slurm/submit_seeds.sh` |
| Evaluation | Metrics and justification | `SPEC_SPINEUNI.md` section 7; `MODEL_CARD.md` |
| Evaluation | Statistical analysis, uncertainty | `spinemtl/engine/stats.py` (bootstrap CI, Wilcoxon, DeLong, McNemar, Holm), `tools/collect_results.py` |
| Evaluation | Calibration | `spinemtl/engine/calibration.py` (ECE, Brier, temperature scaling) |
| Evaluation | Robustness / sensitivity | corruptions (`--robustness`), sequence transfer (`--sequence t1`, `preprocess --sequences`), subgroups |
| Evaluation | External validation | `tools/eval_external.py` (MRSpineSeg, user-provided) - not run in this repository |
| Evaluation | Failure analysis, explainability | `tools/make_figures.py` (worst cases, saliency, attention / MIL maps) |
| Results | Flow of patients, test-set demographics | Paper (counts printed by `tools/make_splits.py`) |
| Results | Performance with CIs, comparison with baselines | `results/*.csv`, `results/tab_*.tex` |
| Discussion | Limitations, bias | `MODEL_CARD.md`; paper |
| Other | Registration, funding, code and data availability | Paper; code in this repository (MIT, `LICENSE`) |
