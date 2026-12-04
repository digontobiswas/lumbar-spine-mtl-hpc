#!/usr/bin/env python3
"""TOPSIS ranking of models from a results CSV (one row per model, one column per metric)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="results/ablation_table.csv", help="input CSV (collect_results.py output)")
    ap.add_argument("--id_col", default="model")
    ap.add_argument("--criteria", nargs="*", default=None, help="criteria columns (default: standard metric set)")
    ap.add_argument("--weights", default=None, help="e.g. 'dice=2,hd95=1' (unlisted criteria weigh 1)")
    ap.add_argument("--entropy", action="store_true", help="use Shannon-entropy weights instead of --weights")
    ap.add_argument("--delta", type=float, default=0.2, help="weight perturbation for the sensitivity check")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    import numpy as np
    import pandas as pd
    from spinemtl.engine import topsis as T

    df = pd.read_csv(args.csv)
    used, dropped = T.select_criteria(df, args.criteria)
    if len(used) < 2 or len(df) < 2:
        raise SystemExit(f"need >= 2 models and >= 2 common criteria (used={used})")
    print(f"criteria used ({len(used)}): {used}")
    if dropped:
        print(f"criteria dropped (missing for some model): {dropped}")
    print("cost criteria:", [c for c in used if T.is_cost(c)])
    x = df[used].astype(float).values
    w = (T.entropy_weights(x, np.array([not T.is_cost(c) for c in used])) if args.entropy
         else T.parse_weights(args.weights, used))
    print("weights:", dict(zip(used, np.round(w, 4))))
    tab = T.rank_table(df, args.id_col, used, w)
    sens = T.sensitivity(df, args.id_col, used, w, args.delta)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "topsis_ranking.csv", index=False)
    sens.to_csv(out / "topsis_sensitivity.csv", index=False)
    (out / "tab_topsis.tex").write_text(T.latex_table(tab, args.id_col))
    print(tab.to_string(index=False))
    print(f"top model changes under +-{args.delta:.0%} weight perturbation: {bool(sens['top_changed'].any())} "
          f"({int(sens['top_changed'].sum())}/{len(sens)} perturbations)")


if __name__ == "__main__":
    main()
