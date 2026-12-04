"""TOPSIS multi-criteria ranking (vector normalisation, user or entropy weights, benefit/cost criteria)."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

COST_PATTERN = re.compile(r"hd95|assd|mae|ece|brier|latency|params|flops|memory", re.I)
DEFAULT_CRITERIA = ["dice", "hd95", "assd", "ap50_disc", "mean_auroc", "pfirrmann_qwk", "level_acc", "report_field_acc"]


def is_cost(name: str) -> bool:
    """Cost criteria (smaller is better): HD95, ASSD, Pfirrmann MAE, ECE, Brier, latency, params, ..."""
    return bool(COST_PATTERN.search(name))


def entropy_weights(x: np.ndarray, benefit: np.ndarray) -> np.ndarray:
    """Shannon-entropy objective weights: min-max scale each column (cost columns inverted), p_ij = x_ij / sum_i x_ij,
    e_j = -(1/ln m) sum p ln p, w_j = (1 - e_j) / sum(1 - e). Equal weights if all columns are constant."""
    m = x.shape[0]
    lo, hi = x.min(0), x.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    s = np.where(benefit, (x - lo) / span, (hi - x) / span) + 1e-12
    p = s / s.sum(0)
    e = -(p * np.log(p)).sum(0) / np.log(m) if m > 1 else np.ones(x.shape[1])
    d = 1.0 - e
    return d / d.sum() if d.sum() > 0 else np.full(x.shape[1], 1.0 / x.shape[1])


def topsis(x: np.ndarray, weights: Sequence[float], benefit: Sequence[bool]) -> Dict[str, np.ndarray]:
    """Standard TOPSIS. x (alternatives x criteria). Returns normalised/weighted matrices, ideal / anti-ideal
    solutions, distances d_plus / d_minus, closeness C_i = d- / (d+ + d-) in [0,1] and 1-based ranks."""
    x = np.asarray(x, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    b = np.asarray(benefit, bool)
    norm = np.sqrt((x ** 2).sum(0))
    r = x / np.where(norm > 0, norm, 1.0)               # vector normalisation
    v = r * w
    ideal = np.where(b, v.max(0), v.min(0))
    anti = np.where(b, v.min(0), v.max(0))
    d_plus = np.sqrt(((v - ideal) ** 2).sum(1))
    d_minus = np.sqrt(((v - anti) ** 2).sum(1))
    denom = d_plus + d_minus
    c = np.where(denom > 0, d_minus / np.where(denom > 0, denom, 1.0), 0.0)
    ranks = (-c).argsort(kind="stable").argsort() + 1
    return {"norm": r, "weighted": v, "ideal": ideal, "anti_ideal": anti, "d_plus": d_plus, "d_minus": d_minus,
            "closeness": c, "rank": ranks}


def select_criteria(df: pd.DataFrame, criteria: Optional[Sequence[str]] = None) -> Tuple[List[str], List[str]]:
    """(usable criteria, dropped criteria): only columns available (finite) for ALL compared models are kept."""
    wanted = [c for c in (criteria or DEFAULT_CRITERIA) if c in df.columns]
    used = [c for c in wanted if np.isfinite(pd.to_numeric(df[c], errors="coerce")).all()]
    return used, [c for c in (criteria or DEFAULT_CRITERIA) if c not in used]


def parse_weights(text: Optional[str], criteria: Sequence[str]) -> np.ndarray:
    """'dice=2,hd95=1' -> normalised vector (unspecified criteria default to 1)."""
    w = {c: 1.0 for c in criteria}
    for part in (text or "").split(","):
        if part.strip():
            k, v = part.split("=")
            if k.strip() in w:
                w[k.strip()] = float(v)
    arr = np.array([w[c] for c in criteria])
    return arr / arr.sum()


def rank_table(df: pd.DataFrame, id_col: str, criteria: Sequence[str], weights: np.ndarray) -> pd.DataFrame:
    """Result table (id, closeness, rank, d+, d-) sorted by rank."""
    x = df[list(criteria)].astype(float).values
    res = topsis(x, weights, [not is_cost(c) for c in criteria])
    out = pd.DataFrame({id_col: df[id_col].values, "closeness": res["closeness"], "rank": res["rank"],
                        "d_plus": res["d_plus"], "d_minus": res["d_minus"]})
    return out.sort_values("rank").reset_index(drop=True)


def sensitivity(df: pd.DataFrame, id_col: str, criteria: Sequence[str], weights: np.ndarray,
                delta: float = 0.2) -> pd.DataFrame:
    """Recompute the ranking with each criterion's weight scaled by (1 +- delta) (re-normalised) and report
    the top-ranked model and whether it differs from the baseline top model."""
    base_top = rank_table(df, id_col, criteria, weights).iloc[0][id_col]
    rows = []
    for j, c in enumerate(criteria):
        for sign in (-1, 1):
            w = weights.copy()
            w[j] *= 1 + sign * delta
            w = w / w.sum()
            tab = rank_table(df, id_col, criteria, w)
            rows.append({"criterion": c, "change": f"{sign * delta:+.0%}", "top_model": tab.iloc[0][id_col],
                         "top_changed": bool(tab.iloc[0][id_col] != base_top),
                         "closeness_top": float(tab.iloc[0]["closeness"])})
    return pd.DataFrame(rows)


def latex_table(tab: pd.DataFrame, id_col: str, caption: str = "TOPSIS ranking", label: str = "tab:topsis") -> str:
    """booktabs table of the ranking."""
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{lrr}", "\\toprule", "Model & Closeness $C_i$ & Rank \\\\", "\\midrule"]
    for _, r in tab.iterrows():
        lines.append(f"{str(r[id_col]).replace('_', chr(92) + '_')} & {r['closeness']:.4f} & {int(r['rank'])} \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"
