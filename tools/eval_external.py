#!/usr/bin/env python3
"""Evaluate a SpineUni checkpoint on an external folder of (image, mask) NIfTI/MHA pairs (T2 sagittal).

Images in --images and masks in --masks are paired by file stem (extensions .nii/.nii.gz/.mha/.mhd; a trailing
'_0000' or '_mask' is ignored). The label mapping YAML (e.g. configs/external_mrspineseg.yaml) converts the
external labels to SPIDER-style labels. Pre-processing is identical to SPIDER (LPS, 0.6 mm, canvas, z-score);
there is no T1 (zeros). Reports the same 3D metrics; writes <out>/external_summary.json + per_series.csv.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
EXT = (".nii.gz", ".nii", ".mha", ".mhd")


def stem(p: Path) -> str:
    name = p.name
    for e in EXT:
        if name.endswith(e):
            name = name[: -len(e)]
    return re.sub(r"(_0000|_mask|_seg|_label)$", "", name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--label_map", default="configs/external_mrspineseg.yaml")
    ap.add_argument("--variant", default="dense", choices=["dense", "query", "max", "avg"], help="mask variant to score")
    ap.add_argument("--out", default=None, help="output dir (default: <ckpt dir>/eval_external)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    import numpy as np
    import pandas as pd
    import SimpleITK as sitk
    import yaml
    from spinemtl.data.preprocess import standardize_series
    from spinemtl.engine import metrics as M
    from spinemtl.engine.evaluator import seg_summary, segmentation_summary
    from spinemtl.engine.trainer import autocast_ctx
    from spinemtl.engine.uni_evaluator import load_uni, make_variants, predict_series
    from spinemtl.utils import get_device, write_json

    device = get_device("auto")
    model, _, cfg = load_uni(args.ckpt, args.set, device)
    amp_ctx, _ = autocast_ctx(device, bool(cfg.train.amp))
    mapping = {int(k): int(v) for k, v in yaml.safe_load(open(args.label_map))["labels"].items()}
    imgs = {stem(p): p for p in sorted(Path(args.images).iterdir()) if p.name.endswith(EXT)}
    msks = {stem(p): p for p in sorted(Path(args.masks).iterdir()) if p.name.endswith(EXT)}
    rows = []
    for name in sorted(set(imgs) & set(msks)):
        img, msk = sitk.ReadImage(str(imgs[name])), sitk.ReadImage(str(msks[name]))
        arr = sitk.GetArrayFromImage(msk).astype(np.int64)
        new = np.zeros_like(arr)
        for src, dst in mapping.items():
            new[arr == src] = dst
        m2 = sitk.GetImageFromArray(new.astype(np.uint16))
        m2.CopyInformation(msk)
        res = standardize_series(img, m2, None, int(cfg.data.canvas))
        vol_img, vol_msk = res["img"].astype(np.float32), res["msk"].astype(np.int64)
        pred = predict_series(model, vol_img, vol_msk, {}, 0, cfg, device, amp_ctx)
        vol = make_variants(pred, model.disc_idx).get(args.variant, make_variants(pred, model.disc_idx)["dense"])
        gt_inst = np.where(vol_msk >= 200, vol_msk - 200, 0)
        seg, _, _ = segmentation_summary(vol, gt_inst, res["meta"]["spacing_mm"])
        seg.update({"series_id": name, "patient_id": name})
        rows.append(seg)
        print(f"{name}: Dice {seg['dice_ivd']:.4f}", flush=True)
    if not rows:
        raise SystemExit("no (image, mask) pairs found")
    out = Path(args.out) if args.out else Path(args.ckpt).resolve().parent / "eval_external"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "external_per_series.csv", index=False)
    write_json({"segmentation": seg_summary(df, True), "variant": args.variant, "n_cases": len(rows)}, out / "external_summary.json")
    print(f"mean Dice {df['dice_ivd'].mean():.4f} over {len(rows)} cases -> {out}")


if __name__ == "__main__":
    main()
