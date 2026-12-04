"""Clinical losses: masked pathology BCE, CORN ordinal loss (Pfirrmann), smoothed level CE."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def pathology_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor) -> Optional[torch.Tensor]:
    """BCE-with-logits on (N,7) with per-label pos_weight; labels < 0 are unknown and masked. None if empty."""
    mask = labels >= 0
    if not bool(mask.any()):
        return None
    bce = F.binary_cross_entropy_with_logits(logits.float(), labels.clamp(min=0).float(),
                                             pos_weight=pos_weight.to(logits.device), reduction="none")
    return (bce * mask).sum() / mask.sum()


def corn_loss(logits: torch.Tensor, y: torch.Tensor) -> Optional[torch.Tensor]:
    """CORN (Shi et al. 2023) for y in 1..5 (y<=0 ignored): task j uses samples with y >= j, target 1[y > j]."""
    j = torch.arange(1, logits.shape[1] + 1, device=logits.device)[None]          # (1,4)
    yy = y[:, None]
    mask = (yy >= j) & (yy > 0)
    if not bool(mask.any()):
        return None
    target = (yy > j).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    return (bce * mask).sum() / mask.sum()


def corn_decode(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """P(y>j) = prod_{i<=j} sigmoid(f_i); returns (grade = 1 + sum 1[P>0.5], expected = 1 + sum P)."""
    p = torch.cumprod(torch.sigmoid(logits.float()), dim=1)
    return 1 + (p > 0.5).sum(1), 1 + p.sum(1)


def level_loss(logits: torch.Tensor, y: torch.Tensor, smoothing: float) -> Optional[torch.Tensor]:
    """Cross-entropy with label smoothing, ignoring y == -1. None if no valid sample."""
    mask = y >= 0
    if not bool(mask.any()):
        return None
    return F.cross_entropy(logits[mask].float(), y[mask], label_smoothing=smoothing)
