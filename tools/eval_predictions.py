#!/usr/bin/env python3
"""Evaluate external predictions (e.g. nnU-Net) with OUR 3D metrics; writes runs/<name>/eval_t2/ in the same format."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True, help="folder with spider_<id>.nii.gz predictions (label > 0 = disc)")
    ap.add_argument("--name", required=True, help="results go to runs/<name>/eval_t2")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", default="official")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    import json
    import numpy as np
    import pandas as pd
    import SimpleITK as sitk
    from spinemtl.data import labels as L
    from spinemtl.data.dataset import SeriesStore
    from spinemtl.engine.evaluator import seg_summary, segmentation_summary
    from spinemtl.utils import write_json

    sp = json.load(open(args.splits))[args.split]
    store = SeriesStore(args.processed)
    grad = L.load_gradings(Path(args.processed) / "radiological_gradings.csv")
    out = Path(args.runs) / args.name / "eval_t2"
    out.mkdir(parents=True, exist_ok=True)
    summaries, tables = {}, {}
    for key in ("val", "test"):
        ser, disc = [], []
        for pid in sp[key]:
            f = Path(args.pred) / f"spider_{pid:03d}.nii.gz"
            if not f.exists():
                continue
            _, msk, meta = store.get(pid)
            gt_inst = np.where(np.asarray(msk).astype(np.int64) >= 200, np.asarray(msk).astype(np.int64) - 200, 0)
            pred = sitk.GetArrayFromImage(sitk.ReadImage(str(f))) > 0
            seg, _, per_disc = segmentation_summary(pred, gt_inst, meta["spacing_mm"])
            seg.update({"series_id": f"{pid}_t2", "patient_id": pid, "manufacturer": meta.get("manufacturer", ""),
                        "field_strength": meta.get("field_strength", float("nan"))})
            ser.append(seg)
            disc += [{"series_id": f"{pid}_t2", "patient_id": pid, "disc": k, "dice": d, "voxels": v,
                      "pfirrmann": grad[(pid, k)]["pfirr"] if (pid, k) in grad else -1} for k, (d, v) in per_disc.items()]
        if ser:
            df = pd.DataFrame(ser)
            summaries[key] = {"segmentation": seg_summary(df, key == "test"), "checkpoint": args.pred}
            write_json(summaries[key], out / f"{key}_summary.json")
            tables[key] = (df, pd.DataFrame(disc))
    if "test" not in tables:
        raise SystemExit("no test predictions found")
    cols = ["series_id", "patient_id", "manufacturer", "field_strength", "dice_ivd", "hd95_ivd", "assd_ivd",
            "ivd_instance_dice", "ivd_detected"]
    tables["test"][0][cols].to_csv(out / "test_segmentation_per_series.csv", index=False)
    tables["test"][1].to_csv(out / "test_segmentation_per_disc.csv", index=False)
    s = summaries["test"]["segmentation"]
    print(f"{args.name}: Dice {s['dice_ivd_mean']:.4f} HD95 {s['hd95_ivd_mean']:.2f} mm (n={s['n_series']}) -> {out}")


if __name__ == "__main__":
    main()
