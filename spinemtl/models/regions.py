"""Disc regions (GT instances or predicted components), cores, rings, soft weights and centroids."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from ..data.labels import MIN_DISC_PX


@dataclass
class GTRegions:
    """Ground-truth style disc description: instance map (B,H,W), disc ids (B,D) (0 = pad), validity (B,D)."""
    inst: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor

    def to_regions(self) -> "Regions":
        masks = (self.inst[:, None] == self.ids[:, :, None, None]) & self.valid[:, :, None, None]
        slot = torch.arange(self.ids.shape[1], device=self.ids.device).expand_as(self.ids)
        return Regions(masks, self.valid.clone(), torch.where(self.valid, slot, torch.full_like(slot, -1)))


@dataclass
class Regions:
    """Disc regions R_k: masks (B,D,H,W) bool, valid (B,D), matched (B,D) = index of the GT disc slot (-1 none)."""
    masks: torch.Tensor
    valid: torch.Tensor
    matched: torch.Tensor


def dilate(masks: torch.Tensor, r: int) -> torch.Tensor:
    """Binary dilation of (B,D,H,W) masks by r pixels (square element) via max-pooling; returns float."""
    m = masks.float()
    if r <= 0:
        return m
    b, d, h, w = m.shape
    out = F.max_pool2d(m.reshape(b * d, 1, h, w), 2 * r + 1, stride=1, padding=r)
    return out.reshape(b, d, h, w)


def ring_masks(masks: torch.Tensor, ring_px: int) -> torch.Tensor:
    """Q_k = dilate(R_k, ring_px) minus R_k (float)."""
    return (dilate(masks, ring_px) - masks.float()).clamp(min=0)


def soft_weights(prob: torch.Tensor, masks: torch.Tensor, core_dilate: int) -> torch.Tensor:
    """w_k = p_hat * 1[dilate(R_k, core_dilate)] with p_hat (B,H,W) NOT detached."""
    return prob[:, None] * dilate(masks, core_dilate)


def centroids(masks: torch.Tensor) -> torch.Tensor:
    """Normalised (row, col) centroids (B,D,2) in [0,1] (zeros for empty masks)."""
    m = masks.float()
    _, _, h, w = m.shape
    area = m.sum((2, 3)).clamp(min=1.0)
    rows = torch.arange(h, device=m.device, dtype=m.dtype)
    cols = torch.arange(w, device=m.device, dtype=m.dtype)
    r = (m.sum(3) * rows).sum(2) / area / max(h - 1, 1)
    c = (m.sum(2) * cols).sum(2) / area / max(w - 1, 1)
    return torch.stack([r, c], dim=-1)


def regions_from_prediction(prob: torch.Tensor, max_discs: int, gt: Optional[GTRegions] = None,
                            min_px: int = MIN_DISC_PX) -> Regions:
    """Predicted regions: p_hat > 0.5, 8-connected components >= min_px, ordered top->bottom, <= max_discs.

    If `gt` is given every component is matched to the GT disc slot with the largest overlap (-1 if none).
    """
    p = (prob.detach().float() > 0.5).cpu().numpy()
    b, h, w = p.shape
    masks = np.zeros((b, max_discs, h, w), dtype=bool)
    valid = np.zeros((b, max_discs), dtype=bool)
    for i in range(b):
        lab, n = ndi.label(p[i], structure=np.ones((3, 3), dtype=int))
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        keep = [c for c in range(1, n + 1) if sizes[c] >= min_px]
        rows = ndi.center_of_mass(np.ones_like(lab), lab, keep) if keep else []
        order = np.argsort([r[0] for r in rows], kind="stable")[:max_discs]
        for slot, j in enumerate(order):
            masks[i, slot] = lab == keep[j]
            valid[i, slot] = True
    dev = prob.device
    masks_t, valid_t = torch.from_numpy(masks).to(dev), torch.from_numpy(valid).to(dev)
    matched = torch.full(valid_t.shape, -1, dtype=torch.long, device=dev)
    if gt is not None:
        gt_masks = gt.to_regions().masks.float().flatten(2)            # (B,Dg,HW)
        overlap = torch.einsum("bdp,bgp->bdg", masks_t.float().flatten(2), gt_masks)
        best, arg = overlap.max(2)
        matched = torch.where(valid_t & (best > 0), arg, matched)
    return Regions(masks_t, valid_t, matched)
