"""SpineUni losses: Hungarian set loss (class CE, box L1 + GIoU, mask BCE + Dice), grading losses, report CE,
and the total-loss combiner (fixed lambdas or optional uncertainty weighting)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.report import PAD_ID
from ..models.spineuni.boxes import cxcywh_to_xyxy, giou  # noqa: F401  (re-exported for tests)
from ..models.spineuni.matcher import Match, mask_grid, match_batch, target_masks
from .clinical import corn_loss, level_loss, pathology_loss

NO_OBJECT = 3


def dice_per_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Soft Dice loss per mask for (n,h,w) logits / float targets."""
    p = logits.sigmoid().flatten(1)
    t = target.flatten(1)
    return 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)


def layer_set_loss(layer: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], matches: List[Match], lc
                   ) -> Dict[str, torch.Tensor]:
    """Set loss of one decoder layer given its matches. Respects loss.use_det / loss.use_mask switches.

    use_det=false (ablation `uni_nodet`): no box losses and class CE only for DISC targets (vertebra/canal
    targets become no-object), so the queries are supervised by masks + grading only.
    """
    logits = layer["logits"].float()
    b, q, _ = logits.shape
    tgt_cls = torch.full((b, q), NO_OBJECT, dtype=torch.long, device=logits.device)
    bi, qi, ti = [], [], []
    for i, (qs, ts) in enumerate(matches):
        if len(qs):
            bi.append(torch.full((len(qs),), i, dtype=torch.long))
            qi.append(torch.from_numpy(qs))
            ti.append(torch.from_numpy(ts))
    n_match = max(sum(len(x) for x in qi), 1)
    zero = logits.sum() * 0.0
    out = {"cls": zero, "l1": zero, "giou": zero, "bce": zero, "dice": zero}
    if not bi:
        return out
    bi, qi, ti = (torch.cat(x).to(logits.device) for x in (bi, qi, ti))
    mcls = batch["obj_cls"][bi, ti]
    keep_cls = mcls if lc.use_det else torch.where(mcls == 0, mcls, torch.full_like(mcls, NO_OBJECT))
    tgt_cls[bi, qi] = keep_cls
    weight = torch.tensor([1.0, 1.0, 1.0, float(lc.no_object_weight)], device=logits.device)
    out["cls"] = F.cross_entropy(logits.flatten(0, 1), tgt_cls.flatten(), weight=weight)
    if lc.use_det:
        sb, tb = layer["boxes"].float()[bi, qi], batch["obj_box"][bi, ti]
        out["l1"] = F.l1_loss(sb, tb, reduction="sum") / n_match
        g, _ = giou(cxcywh_to_xyxy(sb), cxcywh_to_xyxy(tb))
        out["giou"] = (1 - g).sum() / n_match
    if layer.get("masks") is not None and lc.use_mask:
        grid = mask_grid(layer["masks"])
        tm = target_masks(batch["obj_map"], batch["obj_cls"].shape[1], tuple(grid.shape[-2:]))
        sm, tmm = grid[bi, qi], tm[bi, ti]
        out["bce"] = F.binary_cross_entropy_with_logits(sm, tmm, reduction="none").mean((1, 2)).sum() / n_match
        out["dice"] = dice_per_mask(sm, tmm).sum() / n_match
    return out


def set_loss(layers: List[Dict[str, torch.Tensor]], batch: Dict[str, torch.Tensor], lc
             ) -> Tuple[torch.Tensor, Dict[str, float], List[Match]]:
    """Mean over decoder layers (deep supervision) of  2*CE + 5*L1 + 2*GIoU + 5*BCE + 5*Dice  (weights in lc).

    Judgement call: layers are AVERAGED (not summed) so the scale does not depend on the number of layers.
    Returns (loss, parts, matches of the FINAL layer).
    """
    w = {"cls": lc.w_cls, "l1": lc.w_l1, "giou": lc.w_giou, "bce": lc.w_bce, "dice": lc.w_dice}
    total, parts, final = 0.0, {}, []
    for layer in layers:
        matches = match_batch(layer, batch)
        terms = layer_set_loss(layer, batch, matches, lc)
        total = total + sum(w[k] * v for k, v in terms.items())
        final = matches
        parts = {k: float(v.detach()) for k, v in terms.items()}
    return total / len(layers), parts, final


def disc_pairs(matches: List[Match], batch: Dict[str, torch.Tensor]):
    """(b, query, slot) index tensors of matched pairs whose target is a disc."""
    bi, qi, ti = [], [], []
    for i, (qs, ts) in enumerate(matches):
        for q, t in zip(qs, ts):
            if int(batch["obj_cls"][i, t]) == 0:
                bi.append(i), qi.append(int(q)), ti.append(int(t))
    dev = batch["obj_cls"].device
    return tuple(torch.tensor(x, dtype=torch.long, device=dev) for x in (bi, qi, ti))


def grading_losses(grading: Dict[str, torch.Tensor], matches: List[Match], batch, pos_weight: torch.Tensor, lc
                   ) -> Dict[str, Optional[torch.Tensor]]:
    """Pathology BCE / Pfirrmann CORN / level CE on queries matched to discs (labels < 0 masked)."""
    bi, qi, ti = disc_pairs(matches, batch)
    if bi.numel() == 0:
        return {}
    return {"pathology": pathology_loss(grading["path"][bi, qi], batch["obj_path"][bi, ti], pos_weight),
            "pfirrmann": corn_loss(grading["corn"][bi, qi], batch["obj_pfirr"][bi, ti]),
            "level": level_loss(grading["level"][bi, qi], batch["obj_level"][bi, ti], lc.level_label_smoothing)}


def report_loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Token CE (teacher forcing: logits predict tokens[:,1:]), <pad> ignored."""
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), tokens[:, 1:].flatten(), ignore_index=PAD_ID)


class UniWeighting(nn.Module):
    """Total = seg + l_det*set + l_cls*grading + l_rep*report (fixed), or homoscedastic uncertainty
    sum_i exp(-s_i) L_i + s_i with s_i clamped to [-s_max, s_max] (ablation `uni_uncertainty`)."""

    TASKS = ("seg", "det", "cls", "rep")

    def __init__(self, lc):
        super().__init__()
        self.mode, self.s_max = lc.weighting, float(lc.s_max)
        self.lam = {"seg": 1.0, "det": float(lc.lambda_det), "cls": float(lc.lambda_cls), "rep": float(lc.lambda_rep)}
        self.log_vars = nn.Parameter(torch.zeros(4)) if self.mode == "uncertainty" else None

    def forward(self, losses: Dict[str, Optional[torch.Tensor]]) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, logs = None, {}
        for i, t in enumerate(self.TASKS):
            v = losses.get(t)
            if v is None:
                continue
            logs[f"loss_{t}"] = float(v.detach())
            if self.log_vars is not None:
                s = self.log_vars[i].clamp(-self.s_max, self.s_max)
                term = torch.exp(-s) * v + s
                logs[f"s_{t}"] = float(s.detach())
            else:
                term = self.lam[t] * v
            total = term if total is None else total + term
        if total is None:
            raise RuntimeError("no loss terms")
        return total, logs
