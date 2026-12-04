"""Calibration: ECE, Brier score, reliability-diagram data and temperature scaling (binary / one-vs-rest)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def reliability_bins(prob: Sequence[float], y: Sequence[int], n_bins: int = 10) -> pd.DataFrame:
    """Equal-width confidence bins: count, mean predicted probability, observed positive fraction."""
    p, y = np.asarray(prob, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "count": int(m.sum()),
                     "mean_conf": float(p[m].mean()) if m.any() else float("nan"),
                     "frac_pos": float(y[m].mean()) if m.any() else float("nan")})
    return pd.DataFrame(rows)


def ece(prob: Sequence[float], y: Sequence[int], n_bins: int = 10) -> float:
    """Expected calibration error of a binary probability: sum_b (n_b / N) |frac_pos_b - mean_conf_b|."""
    p = np.asarray(prob, float)
    if p.size == 0:
        return float("nan")
    t = reliability_bins(p, y, n_bins)
    t = t[t["count"] > 0]
    return float((t["count"] / p.size * (t["frac_pos"] - t["mean_conf"]).abs()).sum())


def brier(prob: Sequence[float], y: Sequence[int]) -> float:
    """Brier score mean((p - y)^2)."""
    p, y = np.asarray(prob, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_temperature(prob: Sequence[float], temperature: float) -> np.ndarray:
    """sigmoid(logit(p) / T)."""
    return 1.0 / (1.0 + np.exp(-_logit(np.asarray(prob, float)) / temperature))


def fit_temperature(prob: Sequence[float], y: Sequence[int]) -> float:
    """Temperature minimising the binary NLL on (validation) data; 1.0 when only one class is present."""
    p, y = np.asarray(prob, float), np.asarray(y, float)
    if p.size == 0 or y.min() == y.max():
        return 1.0

    def nll(t: float) -> float:
        q = np.clip(apply_temperature(p, t), 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def calibration_table(val: pd.DataFrame, test: pd.DataFrame, path_names: Sequence[str]) -> pd.DataFrame:
    """Per pathology (columns p_<name>/y_<name>) and Pfirrmann one-vs-rest (columns pg_1..pg_5, pfirr_true):
    ECE and Brier before / after temperature scaling fitted on VALIDATION."""
    rows = []

    def add(name: str, pv, yv, pt, yt):
        t = fit_temperature(pv, yv) if len(pv) else 1.0
        rows.append({"target": name, "n": int(len(pt)), "temperature": t, "ece": ece(pt, yt), "brier": brier(pt, yt),
                     "ece_scaled": ece(apply_temperature(pt, t), yt) if len(pt) else float("nan"),
                     "brier_scaled": brier(apply_temperature(pt, t), yt) if len(pt) else float("nan")})

    for n in path_names:
        if f"p_{n}" not in test.columns:
            continue
        mv, mt = val[f"y_{n}"] >= 0, test[f"y_{n}"] >= 0
        add(n, val.loc[mv, f"p_{n}"].values, val.loc[mv, f"y_{n}"].values, test.loc[mt, f"p_{n}"].values,
            test.loc[mt, f"y_{n}"].values)
    if "pg_1" in test.columns:
        for g in range(1, 6):
            mv, mt = val["pfirr_true"] > 0, test["pfirr_true"] > 0
            add(f"pfirrmann_{g}_vs_rest", val.loc[mv, f"pg_{g}"].values, (val.loc[mv, "pfirr_true"] == g).astype(int).values,
                test.loc[mt, f"pg_{g}"].values, (test.loc[mt, "pfirr_true"] == g).astype(int).values)
    return pd.DataFrame(rows)
