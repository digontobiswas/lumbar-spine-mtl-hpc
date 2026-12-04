"""Statistics for the paper tables: patient-level bootstrap CIs, paired tests, DeLong AUROC test, McNemar,
Holm-Bonferroni correction and effect sizes. Implemented from scratch (scipy only for distributions)."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats as sps


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05,
                 stat: Callable[[np.ndarray], float] = np.mean) -> Tuple[float, float]:
    """Percentile bootstrap CI of `stat` over resampled patients (one value per patient)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    boots = np.array([stat(v[i]) for i in idx]) if stat is not np.mean else v[idx].mean(1)
    return float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def grouped_bootstrap_ci(groups: Sequence[Sequence[float]], metric: Callable[[List[np.ndarray]], float], n: int = 2000,
                         seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Patient-level bootstrap for metrics computed over many items per patient (e.g. AUROC over discs):
    patients are resampled, their item arrays concatenated, then `metric(list of arrays)` evaluated."""
    arrs = [np.asarray(g, float) for g in groups]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(arrs), len(arrs))
        v = metric([arrs[i] for i in pick])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def mean_diff_ci(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Paired mean difference (a - b) with a bootstrap 95% CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = bootstrap_ci(d, n, seed)
    return {"mean_diff": float(np.nanmean(d)), "ci_low": lo, "ci_high": hi}


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta = P(a > b) - P(a < b) over all pairs, in [-1, 1]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None]).sum()
    lt = (a[:, None] < b[None]).sum()
    return float((gt - lt) / (a.size * b.size))


# ----------------------------------------------------------------------------- paired tests
def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value on paired samples (1.0 when all differences are zero)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if d.size == 0 or np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(a[ok], b[ok]).pvalue)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """McNemar test on paired binary correctness (exact binomial on the discordant pairs)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sps.binom.cdf(min(n01, n10), n, 0.5)))


def holm_bonferroni(pvals: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input), capped at 1."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def significance_marker(p: float) -> str:
    """'***' p<0.001, '**' p<0.01, '*' p<0.05, '' otherwise."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ----------------------------------------------------------------------------- DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    out = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        out[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    res = np.empty(n)
    res[order] = out
    return res


def _delong_components(preds: np.ndarray, n_pos: int):
    """Fast DeLong structural components. preds (k, n) with the positives first. Returns (auc (k,), cov (k,k))."""
    k, n = preds.shape
    m, nn = n_pos, n - n_pos
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in preds])
    auc = tz[:, :m].sum(1) / m / nn - (m + 1.0) / 2.0 / nn
    v01 = (tz[:, :m] - tx) / nn
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / nn
    return auc, np.atleast_2d(cov)


def delong_auc_var(y: Sequence[int], score: Sequence[float]) -> Tuple[float, float]:
    """(AUROC, DeLong variance of the AUROC)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    auc, cov = _delong_components(np.asarray(score, float)[order][None], int(y.sum()))
    return float(auc[0]), float(cov[0, 0])


def delong_test(y: Sequence[int], score_a: Sequence[float], score_b: Sequence[float]) -> Dict[str, float]:
    """Two-sided DeLong test for two correlated AUROCs on the same labels. Returns auc_a, auc_b, z, p."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return {"auc_a": float("nan"), "auc_b": float("nan"), "z": float("nan"), "p": float("nan")}
    order = np.argsort(-y, kind="stable")
    preds = np.stack([np.asarray(score_a, float)[order], np.asarray(score_b, float)[order]])
    auc, cov = _delong_components(preds, int(y.sum()))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 1e-18:
        return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "z": 0.0, "p": 1.0}
    z = (auc[0] - auc[1]) / np.sqrt(var)
    return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "z": float(z), "p": float(2 * sps.norm.sf(abs(z)))}
