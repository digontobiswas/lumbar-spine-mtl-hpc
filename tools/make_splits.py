#!/usr/bin/env python3
"""Create data/splits.json (official split + 5-fold CV) from processed data (see SPEC section 3)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinemtl.data.splits import write_splits  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_val", type=int, default=27, help="validation patients of the official split")
    args = ap.parse_args()
    write_splits(args.processed, args.out, args.seed, args.n_val)


if __name__ == "__main__":
    main()
