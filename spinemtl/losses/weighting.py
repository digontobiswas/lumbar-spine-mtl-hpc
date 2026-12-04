"""Task weighting: homoscedastic uncertainty (learnable s_i) or fixed weights."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

TASKS = ("seg", "pathology", "pfirrmann", "level")
CLINICAL = ("pathology", "pfirrmann", "level")


class TaskWeighting(nn.Module):
    """L = sum_i exp(-s_i) L_i + s_i with s_i = clamp(param_i, -s_max, s_max); or sum_i w_i L_i.

    Clinical terms are multiplied by the ramp-up factor rho. Tasks whose loss is None (no valid labels in
    the batch) are skipped, so their s_i receives no spurious gradient.
    """

    def __init__(self, lc):
        super().__init__()
        self.mode, self.s_max = lc.weighting, float(lc.s_max)
        self.fixed = {k: float(v) for k, v in lc.fixed_weights.items()}
        self.log_vars = nn.Parameter(torch.zeros(len(TASKS))) if self.mode == "uncertainty" else None

    def s_values(self) -> Dict[str, float]:
        if self.log_vars is None:
            return {}
        s = self.log_vars.detach().clamp(-self.s_max, self.s_max)
        return {f"s_{t}": float(s[i]) for i, t in enumerate(TASKS)}

    def forward(self, losses: Dict[str, Optional[torch.Tensor]], rho: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
        total, logs = None, {}
        for i, task in enumerate(TASKS):
            loss = losses.get(task)
            if loss is None:
                continue
            logs[f"loss_{task}"] = float(loss.detach())
            if self.log_vars is not None:
                s = self.log_vars[i].clamp(-self.s_max, self.s_max)
                term = torch.exp(-s) * loss + s
            else:
                term = self.fixed[task] * loss
            if task in CLINICAL:
                term = rho * term
            total = term if total is None else total + term
        if total is None:
            raise RuntimeError("no loss terms available")
        logs.update(self.s_values())
        return total, logs
