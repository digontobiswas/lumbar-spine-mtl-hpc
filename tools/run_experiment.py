#!/usr/bin/env python3
"""Run S1 -> S2 -> S3 -> S4 -> evaluation (resumable), or the single-task baseline (see SPEC section 9)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = [("s1", "stage1_seg.yaml", None), ("s2", "stage2_clinical.yaml", "s1"),
          ("s3", "stage3_joint.yaml", "s2"), ("s4", "stage4_aggregate.yaml", "s3")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default=None, help="experiment name (runs/<name>_s1 ... runs/<name>_s4)")
    ap.add_argument("--baseline", action="store_true", help="run the single-task control + evaluation instead")
    ap.add_argument("--config_dir", default=str(ROOT / "configs"))
    ap.add_argument("--extra_config", nargs="*", action="extend", default=[],
                    help="YAML overlays applied to every stage (e.g. configs/debug_cpu.yaml)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="overrides passed to every stage, e.g. data.seg_target=anatomy")
    args = ap.parse_args()
    if args.name is None and not args.baseline:
        ap.error("--name is required unless --baseline is given")
    from spinemtl.config import load_config
    from spinemtl.engine.evaluator import evaluate
    from spinemtl.engine.trainer import run_stage

    cdir = Path(args.config_dir)
    if args.baseline:
        name = args.name or "baseline_seg_only"
        cfg = load_config(cdir / "baseline_seg_only.yaml", args.extra_config, args.set + [f"experiment={name}"])
        run_dir = Path(cfg.output_dir) / name
        if not (run_dir / "DONE").exists():
            run_stage(cfg)
        evaluate(str(run_dir / "best.pt"), sets=args.set)
        return

    out_dir = None
    for suffix, yaml_name, prev in STAGES:
        sets = list(args.set) + [f"experiment={args.name}_{suffix}"]
        if prev is not None:
            sets.append(f"train.init_from={out_dir}/{args.name}_{prev}/best.pt")
        cfg = load_config(cdir / yaml_name, args.extra_config, sets)
        out_dir = cfg.output_dir
        run_dir = Path(out_dir) / f"{args.name}_{suffix}"
        if (run_dir / "DONE").exists():
            print(f"[skip] {run_dir} already finished", flush=True)
            continue
        print(f"=== stage {suffix}: {run_dir}", flush=True)
        run_stage(cfg)
    ckpt = str(Path(out_dir) / f"{args.name}_s4" / "best.pt")
    evaluate(ckpt, sets=args.set)
    evaluate(ckpt, no_refine=True, sets=args.set)


if __name__ == "__main__":
    main()
