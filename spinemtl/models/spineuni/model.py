"""SpineUni: dense SpineResUNet + pixel decoder + SpineFormer + text prompts + report decoder."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ...data.dataset import n_input_channels
from ...data.labels import disc_class, n_seg_classes
from ..baselines import BASELINES, BaselineUNet
from ..resenc_unet import SpineResUNet
from .former import SpineFormer
from .heads import ReportDecoder
from .pixel_decoder import PixelDecoder, grad_scale
from .text import TASK_REPORT, TaskTextEncoder


class SpineUni(nn.Module):
    """Unified model. `encode` runs the backbone once; `query_forward` runs the former for a task prompt.

    Gradient isolation: former inputs pass through `grad_scale(aux_grad_scale)`, and the attention masks are
    detached (see former.make_attn_mask), so auxiliary losses reach the backbone only through feature maps.
    """

    def __init__(self, cfg):
        super().__init__()
        m, d = cfg.model, cfg.data
        self.n_classes, self.disc_idx = n_seg_classes(d.seg_target), disc_class(d.seg_target)
        if m.name in BASELINES:      # U-Net / Attention U-Net / UNet++ baselines: dense segmentation only
            if m.use_former:
                raise ValueError("baselines are dense-only: set model.use_former=false")
            self.backbone = BaselineUNet(m.name, n_input_channels(d), self.n_classes, m.widths, m.deep_supervision,
                                         m.boundary_head)
        else:
            self.backbone = SpineResUNet(n_input_channels(d), self.n_classes, m.widths, m.blocks, m.saa_stages,
                                         m.saa_heads, m.dropout, m.deep_supervision, m.boundary_head)
        self.use_former = bool(m.use_former)
        self.use_cls, self.use_report = bool(m.use_cls), bool(m.use_report)
        self.query_mask = bool(m.query_mask)
        self.aux_grad_scale = float(m.aux_grad_scale)
        self.dim = int(m.dim)
        if self.use_former:
            t = cfg.text
            self.text = TaskTextEncoder(self.dim, t.encoder, t.cache_dir, t.model, int(t.n_learned_tokens), int(t.max_tokens))
            self.pixel_decoder = PixelDecoder(self.backbone.feature_channels(), self.dim)
            f = cfg.former
            self.former = SpineFormer(self.dim, int(m.num_queries), int(f.layers), int(f.heads), int(f.ffn),
                                      int(d.n_levels), detach_mask=bool(f.detach_mask), query_mask=self.query_mask)
            self.report = ReportDecoder(self.dim, int(cfg.report.layers), int(cfg.report.heads),
                                        int(cfg.report.max_len)) if self.use_report else None

    def encode(self, x: torch.Tensor) -> Dict[str, object]:
        """Dense outputs of the backbone: {logits, ds, boundary, feats}."""
        return self.backbone(x)

    def query_forward(self, bb: Dict[str, object], task: int) -> Dict[str, object]:
        """Former outputs for a task prompt (see SpineFormer.forward)."""
        feats = {k: grad_scale(v, self.aux_grad_scale) for k, v in bb["feats"].items() if k in ("d3", "d2", "d1")}
        memory, mask_feat = self.pixel_decoder(feats)
        b = mask_feat.shape[0]
        text, tmask = self.text.tokens(task, b)
        return self.former(memory, mask_feat, text, tmask, self.text.task_embedding(task, b))

    def report_memory(self, disc: torch.Tensor, disc_k: torch.Tensor, disc_mask: torch.Tensor):
        """Memory for the report decoder from disc embeddings (B,M,D), disc indices (B,M), validity (B,M)."""
        text, tmask = self.text.tokens(TASK_REPORT, disc.shape[0])
        return self.report.build_memory(text, tmask, disc, disc_k, disc_mask)

    def forward(self, x: torch.Tensor, task: Optional[int] = None) -> Dict[str, object]:
        out = dict(self.encode(x))
        if task is not None and self.use_former:
            out["q"] = self.query_forward(out, task)
        return out
