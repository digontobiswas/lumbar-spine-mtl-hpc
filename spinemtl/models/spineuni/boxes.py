"""Box utilities (normalised cx,cy,w,h <-> xyxy, broadcasting GIoU)."""
from __future__ import annotations

from typing import Tuple

import torch


def cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    """(...,4) cx,cy,w,h -> x0,y0,x1,y1."""
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def giou(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(GIoU, IoU) of xyxy boxes `a`, `b` with broadcastable leading dims (use a[:,None], b[None] for pairwise)."""
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
    wh = (torch.min(a[..., 2:], b[..., 2:]) - torch.max(a[..., :2], b[..., :2])).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a + area_b - inter
    iou = inter / union.clamp(min=1e-7)
    wh_c = (torch.max(a[..., 2:], b[..., 2:]) - torch.min(a[..., :2], b[..., :2])).clamp(min=0)
    enc = wh_c[..., 0] * wh_c[..., 1]
    return iou - (enc - union) / enc.clamp(min=1e-7), iou
