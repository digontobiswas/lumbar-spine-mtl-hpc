#!/usr/bin/env python3
"""Paired Wilcoxon test on per-series Dice between two eval directories (e.g. full vs anatomy)."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("eval_a", help="eval dir A, e.g. runs/full_s4/eval_t2")
    ap.add_argument("eval_b", help="eval dir B, e.g. runs/anatomy_s4/eval_t2")
    args = ap.parse_args()
    a = pd.read_csv(f"{args.eval_a}/test_segmentation_per_series.csv").set_index("series_id")["dice_ivd"]
    b = pd.read_csv(f"{args.eval_b}/test_segmentation_per_series.csv").set_index("series_id")["dice_ivd"]
    common = a.index.intersection(b.index)
    if len(common) == 0:
        raise SystemExit("no common series")
    da, db = a.loc[common].values, b.loc[common].values
    diff = da - db
    p = float("nan") if np.allclose(diff, 0) else float(wilcoxon(da, db).pvalue)
    print(f"series: {len(common)}  mean Dice A {da.mean():.4f}  B {db.mean():.4f}  mean diff (A-B) {diff.mean():+.4f}")
    print(f"paired Wilcoxon p = {p:.4g}")


if __name__ == "__main__":
    main()
