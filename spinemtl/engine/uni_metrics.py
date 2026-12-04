"""Detection (COCO-style AP, implemented from scratch) and text (BLEU-4, ROUGE-L) metrics."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
Det = Tuple[int, float, np.ndarray]     # (image id, score, xyxy box)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes (n,4) x (m,4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None] - inter
    return inter / np.maximum(union, 1e-12)


def average_precision(dets: Sequence[Det], gts: Dict[int, np.ndarray], iou_thr: float) -> float:
    """AP at one IoU threshold: detections sorted by score, greedy matching to the best unmatched GT of the same
    image, 101-point interpolated precision envelope. NaN if there is no ground truth."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan")
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    tp = np.zeros(len(order))
    for r, i in enumerate(order):
        img, _, box = dets[i]
        g = gts.get(img)
        if g is None or len(g) == 0:
            continue
        iou = iou_matrix(box[None], g)[0]
        iou[used[img]] = -1.0
        j = int(iou.argmax())
        if iou[j] >= iou_thr:
            used[img][j], tp[r] = True, 1
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side="left")
    return float(np.mean([prec[j] if j < len(prec) else 0.0 for j in idx]))


def detection_metrics(dets: Dict[int, List[Det]], gts: Dict[int, Dict[int, np.ndarray]],
                      names: Sequence[str] = ("disc", "vertebra", "canal")) -> Dict[str, float]:
    """AP50 and AP50:95 per class plus mean (NaN-aware). `dets[c]`, `gts[c]` keyed by class id."""
    out: Dict[str, float] = {}
    ap50, ap = [], []
    for c, name in enumerate(names):
        a50 = average_precision(dets.get(c, []), gts.get(c, {}), 0.5)
        aall = np.array([average_precision(dets.get(c, []), gts.get(c, {}), t) for t in IOU_THRS])
        out[f"ap50_{name}"], out[f"ap50_95_{name}"] = a50, float(np.mean(aall)) if np.isfinite(aall).all() else float("nan")
        ap50.append(a50), ap.append(out[f"ap50_95_{name}"])
    out["map50"] = float(np.nanmean(ap50)) if np.isfinite(ap50).any() else float("nan")
    out["map50_95"] = float(np.nanmean(ap)) if np.isfinite(ap).any() else float("nan")
    return out


def _ngrams(t: Sequence[str], n: int) -> Counter:
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def bleu4(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> float:
    """Corpus BLEU-4 (single reference, brevity penalty, add-one smoothing for n>1)."""
    match, total = [0] * 4, [0] * 4
    rl = hl = 0
    for r, h in zip(refs, hyps):
        rl, hl = rl + len(r), hl + len(h)
        for n in range(1, 5):
            hn, rn = _ngrams(h, n), _ngrams(r, n)
            match[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    if hl == 0:
        return 0.0
    logp = 0.0
    for n in range(4):
        m, t = (match[n], total[n]) if n == 0 else (match[n] + 1, total[n] + 1)
        if m == 0 or t == 0:
            return 0.0
        logp += math.log(m / t) / 4
    bp = 1.0 if hl > rl else math.exp(1 - rl / max(hl, 1))
    return float(bp * math.exp(logp))


def rouge_l(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> float:
    """Mean ROUGE-L F1 (longest common subsequence over tokens)."""
    scores = []
    for r, h in zip(refs, hyps):
        if not r or not h:
            scores.append(0.0)
            continue
        dp = np.zeros((len(r) + 1, len(h) + 1), int)
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                dp[i, j] = dp[i - 1, j - 1] + 1 if r[i - 1] == h[j - 1] else max(dp[i - 1, j], dp[i, j - 1])
        lcs = dp[-1, -1]
        p, rc = lcs / len(h), lcs / len(r)
        scores.append(0.0 if lcs == 0 else 2 * p * rc / (p + rc))
    return float(np.mean(scores)) if scores else 0.0
