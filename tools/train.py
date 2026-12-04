#!/usr/bin/env python3
"""Train one stage (1-3: segmentation / clinical / joint, 4: MIL aggregation) from a YAML config."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="stage config, e.g. configs/stage1_seg.yaml")
    ap.add_argument("--extra_config", nargs="*", action="extend", default=[],
                    help="YAML overlays applied after the config (e.g. configs/debug_cpu.yaml)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="overrides, e.g. train.epochs=5 data.seg_target=anatomy")
    args = ap.parse_args()
    from spinemtl.config import load_config
    from spinemtl.engine.trainer import run_stage
    run_stage(load_config(args.config, args.extra_config, args.set))


if __name__ == "__main__":
    main()
