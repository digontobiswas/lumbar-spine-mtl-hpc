"""LR schedule (linear warm-up + cosine) and early stopping."""
from __future__ import annotations

import math
from dataclasses import dataclass


def lr_factor(progress: float, total: int, warmup: int, min_ratio: float) -> float:
    """Multiplier of the base lr at (fractional) epoch `progress`: linear warm-up, then cosine to min_ratio."""
    if warmup > 0 and progress < warmup:
        return max(progress, 1e-3) / warmup
    span = max(total - warmup, 1)
    t = min(max((progress - warmup) / span, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


@dataclass
class EarlyStopper:
    """Tracks the best monitored score; stop after `patience` epochs without improvement."""
    patience: int
    best: float = -float("inf")
    bad: int = 0

    def update(self, score: float) -> bool:
        """Returns True if `score` is a new best."""
        if score > self.best:
            self.best, self.bad = score, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience
