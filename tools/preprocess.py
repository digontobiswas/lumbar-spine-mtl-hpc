#!/usr/bin/env python3
"""Pre-process raw SPIDER data into data/processed (see SPEC section 2)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinemtl.data.preprocess import run_preprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw", help="raw SPIDER directory (images/, masks/, csv files)")
    ap.add_argument("--out", default="data/processed", help="output directory")
    ap.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    ap.add_argument("--canvas", type=int, default=512, help="square canvas size (data.canvas)")
    ap.add_argument("--sequences", nargs="*", default=["t2"],
                    help="reference sequences to process: t2 (-> --out) and/or t2_SPACE (-> <out>_t2_SPACE)")
    ap.add_argument("--fallback", default="t1", choices=["t1", "t2_SPACE", "none"],
                    help="reference series for patients without plain T2 (default t1 -> 216 patients, 150/27/39)")
    args = ap.parse_args()
    for seq in args.sequences:
        out = args.out if seq == "t2" else f"{args.out}_{seq}"
        n = run_preprocess(args.raw, out, args.workers, args.canvas, seq, args.fallback)
        print(f"done: {n} patients ({seq}) -> {out}")


if __name__ == "__main__":
    main()
