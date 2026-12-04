#!/usr/bin/env python3
"""Collect runs/*_uni6, *_uni1 (controls/baselines), *_s4 (SpineMTNet) and baseline eval dirs into results/*.csv + LaTeX."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ref", default="uni", help="reference model (full SpineUni) for deltas and significance tests")
    ap.add_argument("--n_boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--no_topsis", action="store_true")
    args = ap.parse_args()
    from spinemtl.engine.collect import collect
    info = collect(Path(args.runs), Path(args.out), args.ref, args.n_boot, not args.no_topsis)
    print(f"models: {info['models']}\nreference: {info['reference']}\ntables: {info['tables']}\nwritten to {args.out}")


if __name__ == "__main__":
    main()
