"""Hungarian matching between predicted queries and ground-truth objects (scipy linear_sum_assignment)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ...data.objects import object_masks
from .boxes import cxcywh_to_xyxy, giou

DEFAULT_COSTS = {"cls": 2.0, "l1": 5.0, "giou": 2.0, "bce": 5.0, "dice": 5.0}
Match = Tuple[np.ndarray, np.ndarray]


def mask_grid(mask_logits: torch.Tensor) -> torch.Tensor:
    """Predicted mask logits (..,h,w) at 1/2 resolution -> the 1/4-resolution grid used for matching and losses.

    Judgement call (spec leaves it open): mask costs/losses use a 1/4-res grid (avg-pooled logits vs. nearest
    sub-sampled targets) instead of 12544 sampled points; simpler, deterministic and cheap.
    """
    return F.avg_pool2d(mask_logits.float(), 2)


def target_masks(obj_map: torch.Tensor, n_obj: int, size: Tuple[int, int]) -> torch.Tensor:
    """(B,H,W) object map -> (B,N,h,w) float masks at `size` (nearest sub-sampling of the map)."""
    small = F.interpolate(obj_map[:, None].float(), size=size, mode="nearest")[:, 0].long()
    return object_masks(small, n_obj).float()


@torch.no_grad()
def hungarian_match(logits: torch.Tensor, boxes: torch.Tensor, mask_logits: Optional[torch.Tensor],
                    t_cls: torch.Tensor, t_box: torch.Tensor, t_mask: Optional[torch.Tensor],
                    w: Optional[Dict[str, float]] = None) -> Match:
    """Optimal assignment for one image. Costs: 2*(-p(class)) + 5*L1 + 2*(1-GIoU) + 5*BCE + 5*Dice (mask
    terms skipped when `mask_logits` is None). Returns (query idx, target idx) numpy arrays."""
    w = w or DEFAULT_COSTS
    if t_cls.numel() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    prob = logits.float().softmax(-1)
    cost = w["cls"] * (-prob[:, t_cls])
    cost = cost + w["l1"] * torch.cdist(boxes.float(), t_box.float(), p=1)
    g, _ = giou(cxcywh_to_xyxy(boxes.float())[:, None], cxcywh_to_xyxy(t_box.float())[None])
    cost = cost + w["giou"] * (1.0 - g)
    if mask_logits is not None and t_mask is not None:
        x, t = mask_logits.flatten(1).float(), t_mask.flatten(1).float()
        bce = (F.softplus(-x) @ t.T + F.softplus(x) @ (1 - t).T) / x.shape[1]
        sig = x.sigmoid()
        dice = 1 - (2 * sig @ t.T + 1) / (sig.sum(1)[:, None] + t.sum(1)[None] + 1)
        cost = cost + w["bce"] * bce + w["dice"] * dice
    r, c = linear_sum_assignment(torch.nan_to_num(cost).cpu().numpy())
    return r.astype(np.int64), c.astype(np.int64)


@torch.no_grad()
def match_batch(layer: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
                w: Optional[Dict[str, float]] = None) -> List[Match]:
    """Match every image of a batch for one decoder-layer output {logits, boxes, masks or None}."""
    out: List[Match] = []
    n_obj = batch["obj_cls"].shape[1]
    masks = layer.get("masks")
    grid = mask_grid(masks) if masks is not None else None
    tmask = target_masks(batch["obj_map"], n_obj, tuple(grid.shape[-2:])) if grid is not None else None
    for b in range(batch["obj_cls"].shape[0]):
        valid = batch["obj_valid"][b]
        idx = valid.nonzero()[:, 0]
        q, t = hungarian_match(layer["logits"][b], layer["boxes"][b], grid[b] if grid is not None else None,
                               batch["obj_cls"][b][idx], batch["obj_box"][b][idx],
                               tmask[b][idx] if tmask is not None else None, w)
        out.append((q, idx.cpu().numpy()[t]))   # target indices refer to the padded object slots
    return out
