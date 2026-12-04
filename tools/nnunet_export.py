#!/usr/bin/env python3
"""Export OUR processed data as nnU-Net v2 Dataset501 (T2 + T1 channels, binary disc label) with our exact split.

train+val patients -> imagesTr/labelsTr (nnU-Net fold 0: train = our train, val = our val via splits_final.json);
test patients -> imagesTs (labels stay in data/processed and are used by tools/eval_predictions.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def case_id(pid: int) -> str:
    return f"spider_{pid:03d}"


def write_volume(arr: np.ndarray, spacing, path: Path) -> None:
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(arr)                      # array axes (sag, row, col) -> sitk (x=col, y=row, z=sag)
    img.SetSpacing((spacing[2], spacing[1], spacing[0]))
    sitk.WriteImage(img, str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", default="official")
    ap.add_argument("--nnunet_raw", required=True, help="$nnUNet_raw")
    ap.add_argument("--nnunet_preprocessed", required=True, help="$nnUNet_preprocessed")
    ap.add_argument("--dataset_id", type=int, default=501)
    ap.add_argument("--name", default="SpineIVD")
    args = ap.parse_args()
    sp = json.load(open(args.splits))[args.split]
    name = f"Dataset{args.dataset_id}_{args.name}"
    raw, series = Path(args.nnunet_raw) / name, Path(args.processed) / "series"
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    for key in ("train", "val", "test"):
        for pid in sp[key]:
            img = np.load(series / f"{pid}_img.npy").astype(np.float32)           # (n, 2, H, W)
            msk = np.load(series / f"{pid}_msk.npy")
            spacing = json.load(open(series / f"{pid}_meta.json"))["spacing_mm"]
            folder = "imagesTs" if key == "test" else "imagesTr"
            for c in range(2):
                write_volume(img[:, c], spacing, raw / folder / f"{case_id(pid)}_{c:04d}.nii.gz")
            if key != "test":
                write_volume((msk >= 200).astype(np.uint8), spacing, raw / "labelsTr" / f"{case_id(pid)}.nii.gz")
    n_train = len(sp["train"]) + len(sp["val"])
    json.dump({"channel_names": {"0": "T2", "1": "T1"}, "labels": {"background": 0, "disc": 1},
               "numTraining": n_train, "file_ending": ".nii.gz"}, open(raw / "dataset.json", "w"), indent=2)
    pre = Path(args.nnunet_preprocessed) / name
    pre.mkdir(parents=True, exist_ok=True)
    json.dump([{"train": [case_id(p) for p in sp["train"]], "val": [case_id(p) for p in sp["val"]]}],
              open(pre / "splits_final.json", "w"), indent=2)
    print(f"wrote {name}: {len(sp['train'])} train / {len(sp['val'])} val / {len(sp['test'])} test -> {raw}")
    print("splits_final.json (fold 0 = our train/val) ->", pre / "splits_final.json")


if __name__ == "__main__":
    main()
