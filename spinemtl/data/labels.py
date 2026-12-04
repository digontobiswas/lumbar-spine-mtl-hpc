"""Segmentation targets, per-disc instance ids and clinical labels from SPIDER masks / gradings."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PATH_NAMES = ["modic", "up_endplate", "low_endplate", "spondylolisthesis", "herniation", "narrowing", "bulging"]
_PATH_COLS = ["Modic", "UP endplate", "LOW endplate", "Spondylolisthesis", "Disc herniation",
              "Disc narrowing", "Disc bulging"]
MIN_DISC_PX = 20


def n_seg_classes(seg_target: str) -> int:
    """Number of segmentation classes."""
    return {"ivd": 2, "anatomy": 4}[seg_target]


def disc_class(seg_target: str) -> int:
    """Class index of 'disc' (1 for ivd, 2 for anatomy)."""
    return {"ivd": 1, "anatomy": 2}[seg_target]


def seg_target(msk: np.ndarray, kind: str) -> np.ndarray:
    """SPIDER label map -> class map. ivd: {0,1=disc}; anatomy: {0, 1=vertebra, 2=disc, 3=canal}."""
    msk = msk.astype(np.int64)
    out = np.zeros(msk.shape, dtype=np.int64)
    if kind == "ivd":
        out[msk >= 200] = 1
    elif kind == "anatomy":
        out[(msk >= 1) & (msk <= 99)] = 1
        out[msk >= 200] = 2
        out[msk == 100] = 3
    else:
        raise ValueError(f"unknown seg_target {kind}")
    return out


def instance_map(msk: np.ndarray) -> np.ndarray:
    """Per-pixel disc index k (disc label 200+k), 0 elsewhere."""
    msk = msk.astype(np.int64)
    return np.where(msk >= 200, msk - 200, 0)


def disc_ids_from_inst(inst: np.ndarray, max_discs: int, min_px: int = MIN_DISC_PX) -> np.ndarray:
    """Ids (>0) of instances with >= min_px pixels, ordered top->bottom by centroid row, truncated to max_discs."""
    ids, counts = np.unique(inst[inst > 0], return_counts=True)
    ids = ids[counts >= min_px]
    if ids.size == 0:
        return ids
    rows = np.array([np.nonzero(inst == k)[0].mean() for k in ids])
    return ids[np.argsort(rows, kind="stable")][:max_discs]


def _find_col(df: pd.DataFrame, name: str) -> str:
    """Column lookup tolerant to case / spelling (e.g. 'Pfirrman' vs 'Pfirrmann')."""
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum()).replace("pfirrmann", "pfirrman")
    for col in df.columns:
        if norm(col) == norm(name):
            return col
    raise KeyError(f"column {name!r} not in gradings csv: {list(df.columns)}")


def load_gradings(csv_path: Path) -> Dict[Tuple[int, int], Dict[str, object]]:
    """{(patient, k): {"path": float[7] (-1 unknown), "pfirr": int (-1 unknown)}}. Modic is binarised (>0)."""
    df = pd.read_csv(csv_path)
    pcol, kcol = _find_col(df, "Patient"), _find_col(df, "IVD label")
    path_cols = [_find_col(df, c) for c in _PATH_COLS]
    pf_col = _find_col(df, "Pfirrman grade")
    out: Dict[Tuple[int, int], Dict[str, object]] = {}
    for _, row in df.iterrows():
        if pd.isna(row[pcol]) or pd.isna(row[kcol]):
            continue
        path = np.full(7, -1.0, dtype=np.float32)
        for j, col in enumerate(path_cols):
            value = row[col]
            if not pd.isna(value):
                path[j] = float(value > 0)  # Modic 0-3 -> (>0); the others are already 0/1
        pf = row[pf_col]
        pfirr = int(pf) if (not pd.isna(pf) and 1 <= int(pf) <= 5) else -1
        out[(int(row[pcol]), int(row[kcol]))] = {"path": path, "pfirr": pfirr}
    return out


def level_label(k: int, n_levels: int) -> int:
    """Level class = k-1 for 1 <= k <= n_levels else -1 (known from the mask label, not from the csv)."""
    return k - 1 if 1 <= k <= n_levels else -1


def disc_labels(gradings: Dict[Tuple[int, int], Dict[str, object]], patient: int, ids: Sequence[int],
                n_levels: int, max_discs: int):
    """Padded per-disc label arrays (path (D,7), pfirr (D,), level (D,), ids (D,), valid (D,))."""
    path = np.full((max_discs, 7), -1.0, dtype=np.float32)
    pfirr = np.full(max_discs, -1, dtype=np.int64)
    level = np.full(max_discs, -1, dtype=np.int64)
    out_ids = np.zeros(max_discs, dtype=np.int64)
    valid = np.zeros(max_discs, dtype=bool)
    for d, k in enumerate(ids[:max_discs]):
        k = int(k)
        out_ids[d], valid[d], level[d] = k, True, level_label(k, n_levels)
        g = gradings.get((patient, k))
        if g is not None:
            path[d], pfirr[d] = g["path"], g["pfirr"]
    return out_ids, path, pfirr, level, valid


def compute_pos_weights(gradings: Dict[Tuple[int, int], Dict[str, object]], patients: Sequence[int]) -> np.ndarray:
    """Per-pathology BCE pos_weight = neg/pos over the TRAIN patients' discs, clamped to [1, 50]."""
    keep = set(int(p) for p in patients)
    rows: List[np.ndarray] = [g["path"] for (p, _), g in gradings.items() if p in keep]
    if not rows:
        return np.ones(7, dtype=np.float32)
    arr = np.stack(rows)
    pos = (arr == 1).sum(0).astype(np.float64)
    neg = (arr == 0).sum(0).astype(np.float64)
    return np.clip(neg / np.maximum(pos, 1.0), 1.0, 50.0).astype(np.float32)
