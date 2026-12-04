#!/usr/bin/env python3
"""Evaluate a checkpoint on the val/test series of a split (see SPEC section 10)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="checkpoint, e.g. runs/full_s4/best.pt")
    ap.add_argument("--split", default=None, help="split name in splits.json (default: from the checkpoint config)")
    ap.add_argument("--no_refine", action="store_true", help="evaluate the coarse (non-DTF) output")
    ap.add_argument("--robustness", action="store_true", help="(--uni) also evaluate synthetic corruptions")
    ap.add_argument("--sequence", default=None, choices=["t2", "t1"], help="(--uni) reference sequence (t1 = transfer test)")
    ap.add_argument("--uni", action="store_true", help="checkpoint is a SpineUni model (uni_evaluator)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="config overrides applied on top of the checkpoint config (e.g. data.root=...)")
    args = ap.parse_args()
    if args.uni:
        from spinemtl.engine.uni_evaluator import evaluate_uni
        evaluate_uni(args.ckpt, args.split, args.set + ([f"eval.sequence={args.sequence}"] if args.sequence else []),
                     robustness=args.robustness)
        return
    from spinemtl.engine.evaluator import evaluate
    evaluate(args.ckpt, args.split, args.no_refine, args.set)


if __name__ == "__main__":
    main()
