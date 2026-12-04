"""Metrics: clinical (AUROC/QWK/...), the composite validation scores, and 3D segmentation metrics."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score, roc_curve

from ..data.labels import PATH_NAMES


# ----------------------------------------------------------------------------- generic binary metrics
def binary_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC; NaN when only one class is present."""
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def binary_auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision; NaN when only one class is present."""
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def youden_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising Youden's J = TPR - FPR (0.5 when only one class is present)."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, s)
    best = int(np.argmax(tpr - fpr))
    t = float(thr[best])
    return 0.5 if not np.isfinite(t) else t


def safe_qwk(y: np.ndarray, p: np.ndarray) -> float:
    """Quadratic-weighted kappa over grades 1..5; 0 if undefined (e.g. a single class)."""
    if len(y) == 0:
        return 0.0
    k = cohen_kappa_score(y, p, weights="quadratic", labels=[1, 2, 3, 4, 5])
    return float(k) if np.isfinite(k) else 0.0


def nanmean(values: Sequence[float]) -> float:
    """Mean ignoring NaN (NaN if nothing is left)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


# ----------------------------------------------------------------------------- clinical accumulation
def clinical_metrics(path_prob: np.ndarray, path_lab: np.ndarray, grade: np.ndarray, pfirr_lab: np.ndarray,
                     level_pred: np.ndarray, level_lab: np.ndarray, thresholds: Optional[np.ndarray] = None
                     ) -> Dict[str, float]:
    """All clinical metrics from per-disc arrays (labels < 0 are unknown and excluded).

    clinical_score = mean(mean AUROC over labels with both classes, max(QWK, 0), level accuracy).
    Fallbacks for tiny sets: mean AUROC -> 0.5 if no label has both classes; undefined level acc -> 0.
    """
    thr = np.full(7, 0.5) if thresholds is None else np.asarray(thresholds)
    out: Dict[str, float] = {}
    aurocs = []
    for j, name in enumerate(PATH_NAMES):
        ok = path_lab[:, j] >= 0 if len(path_lab) else np.zeros(0, bool)
        y, s = path_lab[ok, j].astype(int), path_prob[ok, j]
        auc = binary_auroc(y, s) if ok.any() else float("nan")
        out[f"auroc_{name}"] = auc
        out[f"auprc_{name}"] = binary_auprc(y, s) if ok.any() else float("nan")
        out[f"f1_{name}"] = float(f1_score(y, (s >= thr[j]).astype(int), zero_division=0)) if ok.any() else float("nan")
        aurocs.append(auc)
    mean_auc = nanmean(aurocs)
    out["mean_auroc"] = mean_auc
    pf_ok = pfirr_lab > 0
    out["pfirrmann_qwk"] = safe_qwk(pfirr_lab[pf_ok], grade[pf_ok]) if pf_ok.any() else 0.0
    out["pfirrmann_acc"] = float((pfirr_lab[pf_ok] == grade[pf_ok]).mean()) if pf_ok.any() else float("nan")
    out["pfirrmann_mae"] = float(np.abs(pfirr_lab[pf_ok] - grade[pf_ok]).mean()) if pf_ok.any() else float("nan")
    lv_ok = level_lab >= 0
    out["level_acc"] = float((level_pred[lv_ok] == level_lab[lv_ok]).mean()) if lv_ok.any() else float("nan")
    out["clinical_score"] = float(np.mean([0.5 if not np.isfinite(mean_auc) else mean_auc,
                                           max(out["pfirrmann_qwk"], 0.0),
                                           0.0 if not np.isfinite(out["level_acc"]) else out["level_acc"]]))
    return out


class ClinicalAccumulator:
    """Collects per-disc outputs batch by batch and computes `clinical_metrics`."""

    def __init__(self) -> None:
        self.parts: List[Tuple[np.ndarray, ...]] = []

    def add(self, path_prob, path_lab, grade, pfirr_lab, level_pred, level_lab) -> None:
        self.parts.append(tuple(np.asarray(a) for a in (path_prob, path_lab, grade, pfirr_lab, level_pred, level_lab)))

    def compute(self) -> Dict[str, float]:
        if not self.parts:
            return clinical_metrics(np.zeros((0, 7)), np.zeros((0, 7)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
        cols = [np.concatenate([p[i] for p in self.parts]) for i in range(6)]
        return clinical_metrics(*cols)


# ----------------------------------------------------------------------------- segmentation
def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two boolean arrays (0 if both empty)."""
    s = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / s) if s > 0 else 0.0


def surface(mask: np.ndarray) -> np.ndarray:
    """Surface voxels (mask minus its 6-connected erosion)."""
    return mask & ~ndi.binary_erosion(mask)


def surface_distances(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Distances (mm) from pred-surface to gt-surface and vice versa (anisotropic EDT)."""
    sp, sg = surface(pred), surface(gt)
    to_gt = ndi.distance_transform_edt(~sg, sampling=spacing)
    to_pred = ndi.distance_transform_edt(~sp, sampling=spacing)
    return to_gt[sp], to_pred[sg]


def hd95_assd(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float]) -> Tuple[float, float]:
    """HD95 (95th percentile of the union of both directed distance sets) and ASSD in mm. NaN if empty."""
    if not pred.any() or not gt.any():
        return float("nan"), float("nan")
    d1, d2 = surface_distances(pred, gt, spacing)
    both = np.concatenate([d1, d2])
    return float(np.percentile(both, 95)), float(both.mean())


def components_3d(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """3D connected components (26-connectivity) of a boolean volume."""
    return ndi.label(mask, structure=np.ones((3, 3, 3), dtype=int))


def best_overlap(labelmap: np.ndarray, region: np.ndarray) -> Tuple[int, int]:
    """(component id, overlap voxels) of the label (>0) with the largest overlap with `region`."""
    vals = labelmap[region]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 0, 0
    counts = np.bincount(vals)
    c = int(counts.argmax())
    return c, int(counts[c])


def instance_metrics(pred_cc: np.ndarray, gt_inst: np.ndarray) -> Tuple[float, float, Dict[int, float]]:
    """(instance Dice, detection rate, per-GT-disc matched Dice).

    Each GT disc is matched to the predicted 3D component with maximal overlap; unmatched GT disc -> Dice 0.
    Detection = fraction of GT discs overlapped by any predicted voxel.
    """
    ids = [int(k) for k in np.unique(gt_inst) if k > 0]
    if not ids:
        return float("nan"), float("nan"), {}
    dices, detected = {}, 0
    for k in ids:
        region = gt_inst == k
        comp, ov = best_overlap(pred_cc, region)
        detected += int(ov > 0)
        dices[k] = dice(pred_cc == comp, region) if comp > 0 else 0.0
    return float(np.mean(list(dices.values()))), detected / len(ids), dices


def per_disc_dice(pred: np.ndarray, gt_inst: np.ndarray, margin: int = 8) -> Dict[int, Tuple[float, int]]:
    """Dice of each GT disc vs. the prediction restricted to its bounding box dilated by `margin` voxels in-plane
    (and 1 slice). Returns {k: (dice, gt voxels)}."""
    out = {}
    for k in [int(v) for v in np.unique(gt_inst) if v > 0]:
        region = gt_inst == k
        zs, ys, xs = np.nonzero(region)
        sl = (slice(max(zs.min() - 1, 0), zs.max() + 2), slice(max(ys.min() - margin, 0), ys.max() + margin + 1),
              slice(max(xs.min() - margin, 0), xs.max() + margin + 1))
        out[k] = (dice(pred[sl], region[sl]), int(region.sum()))
    return out


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean over resampled patients."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
