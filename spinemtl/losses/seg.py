"""Segmentation losses: Dice + boundary-weighted CE, deep supervision, boundary head."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Soft Dice over the batch, averaged over foreground classes (class 0 = background excluded)."""
    prob = torch.softmax(logits.float(), 1)
    onehot = F.one_hot(target, prob.shape[1]).permute(0, 3, 1, 2).float()
    inter = (prob * onehot).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice[1:].mean()


def weighted_ce(logits: torch.Tensor, target: torch.Tensor, wmap: torch.Tensor) -> torch.Tensor:
    """Mean of per-pixel CE multiplied by the boundary weight map."""
    return (F.cross_entropy(logits.float(), target, reduction="none") * wmap).mean()


def morph_gradient(mask: torch.Tensor) -> torch.Tensor:
    """3x3 morphological gradient (dilation - erosion) of a (B,H,W) binary mask -> float (B,H,W)."""
    m = mask.float()[:, None]
    dil = F.max_pool2d(m, 3, 1, 1)
    ero = -F.max_pool2d(-m, 3, 1, 1)
    return (dil - ero)[:, 0]


def _resize_nearest(t: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(t[:, None].float(), size=size, mode="nearest")[:, 0]


def seg_term(logits, target, wmap, lc) -> torch.Tensor:
    """dice_w * Dice + ce_w * weighted CE for one logit tensor."""
    return lc.dice_w * dice_loss(logits, target) + lc.ce_w * weighted_ce(logits, target, wmap)


def segmentation_loss(res: Dict[str, object], target: torch.Tensor, wmap: torch.Tensor, disc_idx: int, lc
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Total segmentation loss (coarse/refined weighting, deep supervision, boundary head) and its parts."""
    coarse = seg_term(res["logits"], target, wmap, lc)
    parts = {"seg_coarse": float(coarse.detach())}
    if res["refined"] is not None:
        refined = seg_term(res["refined"], target, wmap, lc)
        parts["seg_refined"] = float(refined.detach())
        total = 1.0 * refined + lc.coarse_w * coarse
    else:
        total = coarse
    for w, logit in zip(lc.ds_weights, res["ds"]):
        size = logit.shape[-2:]
        t = _resize_nearest(target, size).long()
        total = total + w * seg_term(logit, t, _resize_nearest(wmap, size), lc)
    if res["boundary"] is not None:
        bt = morph_gradient(target == disc_idx)
        bl = F.binary_cross_entropy_with_logits(res["boundary"].float()[:, 0], bt)
        parts["boundary"] = float(bl.detach())
        total = total + lc.boundary_head_w * bl
    return total, parts
