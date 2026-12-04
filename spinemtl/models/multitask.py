"""SpineMTNet: backbone + DiscFormer (clinical heads) + Disc-Token Feedback refinement."""
from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from ..data.dataset import n_input_channels
from ..data.labels import disc_class, n_seg_classes
from .disc_former import DiscFormer
from .refine import DiscTokenFeedback
from .regions import GTRegions, Regions, centroids, regions_from_prediction, ring_masks, soft_weights
from .resenc_unet import SpineResUNet


class SpineMTNet(nn.Module):
    """Multi-task network. See SPEC section 5 for the data flow."""

    def __init__(self, cfg):
        super().__init__()
        m, d = cfg.model, cfg.data
        if m.refine and not m.clinical:
            raise ValueError("model.refine requires model.clinical (DTF consumes disc tokens)")
        self.n_classes, self.disc_idx = n_seg_classes(d.seg_target), disc_class(d.seg_target)
        self.max_discs, self.core, self.ring_px = int(d.max_discs), int(m.core_dilate), int(m.ring_px)
        self.stage, self.refine_pred_p = int(cfg.train.stage), float(cfg.train.refine_pred_p)
        self.backbone = SpineResUNet(n_input_channels(d), self.n_classes, m.widths, m.blocks, m.saa_stages,
                                     m.saa_heads, m.dropout, m.deep_supervision, m.boundary_head)
        chans = self.backbone.feature_channels()
        self.disc_former = None
        self.dtf = None
        if m.clinical:
            dc = m.disc
            self.disc_former = DiscFormer(chans, dc.scales, dc.dim, dc.depth, dc.heads, dc.use_ring,
                                          dc.relational, int(d.n_levels))
        if m.refine:
            self.dtf = DiscTokenFeedback(chans["d0"], m.disc.dim, self.n_classes, bool(m.dtf_zero))
        self.dtf_enabled = True  # evaluator may switch DTF off (coarse output)

    # ------------------------------------------------------------------ helpers
    def _disc_branch(self, out: dict, regions: Regions, pooling: str) -> Dict[str, torch.Tensor]:
        """Soft/hard pooling -> DiscFormer. Returns DiscFormer outputs plus the soft weights used."""
        prob = torch.softmax(out["logits"].float(), 1)[:, self.disc_idx]
        soft = soft_weights(prob, regions.masks, self.core)
        weights = soft if pooling == "soft" else regions.masks.float()
        disc = self.disc_former(out["feats"], weights, ring_masks(regions.masks, self.ring_px),
                                centroids(regions.masks), regions.valid)
        disc["soft"] = soft
        return disc

    def _regions(self, prob: torch.Tensor, gt: Optional[GTRegions], mode: str, source: Optional[str]) -> Regions:
        if mode == "infer":
            return regions_from_prediction(prob, self.max_discs)
        if gt is None:
            raise ValueError("training mode needs gt_regions")
        if source is None:
            source = "mix" if self.stage >= 3 else "gt"
        if source == "mix":
            source = "pred" if float(torch.rand(1)) < self.refine_pred_p else "gt"
        if source == "gt":
            return gt.to_regions()
        return regions_from_prediction(prob, self.max_discs, gt=gt)

    # ------------------------------------------------------------------ public API
    def forward(self, x: torch.Tensor, gt_regions: Optional[GTRegions] = None, mode: str = "train",
                pooling: str = "soft", region_source: Optional[str] = None) -> Dict[str, object]:
        """mode='train': regions from GT/pred (see `region_source`: gt|pred|mix); mode='infer': predicted only."""
        if mode not in ("train", "infer"):
            raise ValueError(mode)
        if mode == "infer":
            assert gt_regions is None, "inference must not receive ground-truth regions"
        out = self.backbone(x)
        res: Dict[str, object] = {"logits": out["logits"], "ds": out["ds"], "boundary": out["boundary"],
                                  "refined": None, "final": out["logits"], "regions": None}
        use_dtf = self.dtf is not None and (self.dtf_enabled or mode == "train")
        if self.disc_former is None or (mode == "infer" and not use_dtf):
            return res
        prob = torch.softmax(out["logits"].float(), 1)[:, self.disc_idx]
        regions = self._regions(prob, gt_regions, mode, region_source)
        disc = self._disc_branch(out, regions, pooling)
        res.update({"regions": regions, "tokens": disc["tokens"], "path": disc["path"],
                    "corn": disc["corn"], "level": disc["level"]})
        if use_dtf:
            res["refined"] = self.dtf(out["feats"]["d0"], disc["tokens"], disc["soft"], regions.valid)
            res["final"] = res["refined"]
        return res

    def extract_tokens(self, x: torch.Tensor, regions: Union[GTRegions, Regions], pooling: str = "soft"
                       ) -> Dict[str, torch.Tensor]:
        """Disc tokens + clinical logits for GIVEN regions (GT/oracle or linked 3D components); no DTF."""
        if self.disc_former is None:
            raise RuntimeError("model has no DiscFormer")
        out = self.backbone(x)
        reg = regions.to_regions() if isinstance(regions, GTRegions) else regions
        disc = self._disc_branch(out, reg, pooling)
        disc.update({"logits": out["logits"], "valid": reg.valid})
        return disc
