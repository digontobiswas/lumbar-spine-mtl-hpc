#!/usr/bin/env python3
"""Run the SpineUni stages S1..S6 + evaluation (resumable), or an ablation / control (see SPEC_SPINEUNI section 6)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = [("uni1", "uni_s1_seg.yaml"), ("uni2", "uni_s2_det.yaml"), ("uni3", "uni_s3_cls.yaml"),
          ("uni4", "uni_s4_report.yaml"), ("uni5", "uni_s5_joint.yaml"), ("uni6", "uni_s6_mil.yaml")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default=None, help="experiment name (runs/<name>_uni1 ... runs/<name>_uni6)")
    ap.add_argument("--ablation", default=None, metavar="NAME",
                    help="entry of configs/ablations_spineuni.yaml (its flags/overrides are added; --name defaults to it)")
    ap.add_argument("--seg_only", action="store_true",
                    help="single-task control: only S1 (same nnU-Net-style recipe) + evaluation")
    ap.add_argument("--joint_scratch", action="store_true",
                    help="ablation: no staged training; one joint stage from scratch (epochs = S1 epochs) + S6")
    ap.add_argument("--seed", type=int, default=None, help="random seed (overrides config)")
    ap.add_argument("--split", default=None, help="split name in splits.json, e.g. official or fold0")
    ap.add_argument("--config_dir", default=str(ROOT / "configs"))
    ap.add_argument("--extra_config", nargs="*", action="extend", default=[], help="YAML overlays for every stage")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="overrides passed to every stage, e.g. text.encoder=learned")
    ap.add_argument("--set_stage", nargs="*", action="extend", default=[], metavar="uniK:KEY=VALUE",
                    help="overrides for one stage only, e.g. uni1:train.optim=adamw")
    ap.add_argument("--no_eval", action="store_true", help="train only")
    args = ap.parse_args()
    import yaml
    from spinemtl.config import load_config
    from spinemtl.engine.uni_trainer import run_uni_stage

    if args.ablation:
        table = {}
        for fname in ("ablations_spineuni.yaml", "baselines_seg.yaml"):
            with open(Path(args.config_dir) / fname) as fh:
                table.update(yaml.safe_load(fh))
        entry = table[args.ablation]
        args.seg_only |= "seg_only" in entry.get("flags", [])
        args.joint_scratch |= "joint_scratch" in entry.get("flags", [])
        args.set = list(entry.get("set", [])) + list(args.set)
        args.set_stage = list(entry.get("set_stage", [])) + list(args.set_stage)
        args.name = args.name or args.ablation
    if not args.name:
        ap.error("--name (or --ablation) is required")

    sets = list(args.set)
    if args.seed is not None:
        sets.append(f"seed={args.seed}")
    if args.split:
        sets.append(f"data.split={args.split}")
    per_stage = {}
    for item in args.set_stage:
        stage, kv = item.split(":", 1)
        per_stage.setdefault(stage, []).append(kv)
    cdir = Path(args.config_dir)

    def stage_cfg(suffix: str, yaml_name: str, init: str = ""):
        extra = [f"experiment={args.name}_{suffix}"] + per_stage.get(suffix, [])
        if init:
            extra.append(f"train.init_from={init}")
        return load_config(cdir / yaml_name, args.extra_config, sets + extra)

    def run(suffix, yaml_name, init="", overrides=()):
        cfg = stage_cfg(suffix, yaml_name, init)
        for o in overrides:
            from spinemtl.config import apply_override
            apply_override(cfg, o)
        run_dir = Path(cfg.output_dir) / f"{args.name}_{suffix}"
        if (run_dir / "DONE").exists():
            print(f"[skip] {run_dir} already finished", flush=True)
        else:
            print(f"=== stage {suffix}: {run_dir}", flush=True)
            run_uni_stage(cfg)
        return cfg, str(run_dir / "best.pt")

    from spinemtl.engine.uni_evaluator import evaluate_uni
    if args.seg_only:
        cfg, ckpt = run("uni1", "uni_s1_seg.yaml")
        if not args.no_eval:
            evaluate_uni(ckpt, sets=sets)
        return

    probe = stage_cfg("uni1", "uni_s1_seg.yaml")
    use_cls, use_report = bool(probe.model.use_cls), bool(probe.model.use_report)
    if args.joint_scratch:
        s1_epochs = int(probe.train.epochs)
        cfg, ckpt = run("uni5", "uni_s5_joint.yaml",
                        overrides=[f"train.epochs={s1_epochs}", "train.backbone_lr=0.01", "train.lr=0.0001",
                                   f"train.patience={int(probe.train.patience)}"])
        cfg, ckpt = run("uni6", "uni_s6_mil.yaml", ckpt)
    else:
        prev = ""
        cfg, prev = run("uni1", "uni_s1_seg.yaml")
        cfg, prev = run("uni2", "uni_s2_det.yaml", prev)
        if use_cls:
            cfg, prev = run("uni3", "uni_s3_cls.yaml", prev)
        if use_report:
            cfg, prev = run("uni4", "uni_s4_report.yaml", prev)
        cfg, prev = run("uni5", "uni_s5_joint.yaml", prev)
        cfg, ckpt = run("uni6", "uni_s6_mil.yaml", prev)
    if not args.no_eval:
        evaluate_uni(ckpt, sets=sets)


if __name__ == "__main__":
    main()
