"""Per-slice object targets (boxes, classes, instance maps, disc clinical labels) from a SPIDER label slice.

Classes: 0 = disc (labels >= 200, one instance per disc index k), 1 = vertebra (1..99, one instance per id),
2 = canal (100). Instances are non-overlapping, so instead of N binary masks we keep ONE integer map
`obj_map` (H, W) with value n+1 for object slot n (0 = background); `object_masks` expands it to binary masks.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .labels import level_label

CLS_DISC, CLS_VERT, CLS_CANAL = 0, 1, 2
N_OBJ_CLASSES = 3
MIN_OBJ_PX = 20


def label_to_class(value: int) -> int:
    """Object class of a SPIDER label value."""
    return CLS_DISC if value >= 200 else (CLS_CANAL if value == 100 else CLS_VERT)


def extract_objects(msk: np.ndarray, gradings: Optional[dict], patient: int, n_levels: int, max_objects: int = 24,
                    min_px: int = MIN_OBJ_PX) -> Dict[str, np.ndarray]:
    """Padded object arrays for one (possibly augmented) label slice, ordered top->bottom by centroid row.

    Keys: obj_cls (N,) long (-1 pad), obj_box (N,4) float cx,cy,w,h in [0,1], obj_valid (N,) bool,
    obj_k (N,) long (disc index, 0 otherwise), obj_path (N,7), obj_pfirr (N,), obj_level (N,), obj_map (H,W) long.
    """
    h, w = msk.shape
    n = max_objects
    out = {"obj_cls": np.full(n, -1, np.int64), "obj_box": np.zeros((n, 4), np.float32),
           "obj_valid": np.zeros(n, bool), "obj_k": np.zeros(n, np.int64),
           "obj_path": np.full((n, 7), -1.0, np.float32), "obj_pfirr": np.full(n, -1, np.int64),
           "obj_level": np.full(n, -1, np.int64), "obj_map": np.zeros((h, w), np.int64)}
    found = []
    for val in np.unique(msk[msk > 0]):
        ys, xs = np.nonzero(msk == val)
        if ys.size >= min_px:
            found.append((float(ys.mean()), int(val), ys, xs))
    found.sort(key=lambda t: t[0])
    for slot, (_, val, ys, xs) in enumerate(found[:n]):
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        out["obj_cls"][slot] = label_to_class(val)
        out["obj_box"][slot] = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
        out["obj_valid"][slot] = True
        out["obj_map"][ys, xs] = slot + 1
        if val >= 200:
            k = val - 200
            out["obj_k"][slot], out["obj_level"][slot] = k, level_label(k, n_levels)
            g = gradings.get((patient, k)) if gradings is not None else None
            if g is not None:
                out["obj_path"][slot], out["obj_pfirr"][slot] = g["path"], g["pfirr"]
    return out


def object_masks(obj_map: torch.Tensor, n: int) -> torch.Tensor:
    """(..., H, W) integer map -> (..., n, H, W) bool masks (slot s = value s+1)."""
    ids = torch.arange(1, n + 1, device=obj_map.device).view(*([1] * (obj_map.dim() - 2)), n, 1, 1)
    return obj_map.unsqueeze(-3) == ids
