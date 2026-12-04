#!/usr/bin/env python3
"""Write a tiny fake SPIDER-like raw folder (used by the smoke test). See SPEC section 12."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

N_SLICES, N_K, N_J = 6, 96, 80          # sagittal slices (i), rows (k), columns (j)
SPACING = (3.0, 0.9, 0.9)               # (i, j, k) in mm
ORIENTATIONS = ["LPS", "RAS", "LPS", "RPI", "LAS", "LPS"]  # deliberately not all LPS


def build_volume(rng: np.random.Generator):
    """Numpy arrays [k, j, i] (LPS convention, k grows towards superior): T2, T1, mask."""
    k_ax, j_ax, i_ax = np.meshgrid(np.arange(N_K), np.arange(N_J), np.arange(N_SLICES), indexing="ij")
    msk = np.zeros((N_K, N_J, N_SLICES), dtype=np.uint16)
    # 5 discs (201 lowest = smallest k) alternating with vertebral bodies 1..6 along k in [14, 84)
    seg, edges = 70 / 11.0, 14.0
    jc, ic = 34 + rng.integers(-2, 3), (N_SLICES - 1) / 2.0
    for n in range(11):
        k0, k1 = edges + n * seg, edges + (n + 1) * seg
        if n % 2 == 1:   # disc
            kc, kr = (k0 + k1) / 2, seg / 2
            ell = ((k_ax - kc) / kr) ** 2 + ((j_ax - jc) / 15.0) ** 2 + ((i_ax - ic) / 3.2) ** 2 <= 1
            msk[ell] = 200 + (n // 2) + 1
        else:            # vertebra block
            blk = (k_ax >= k0) & (k_ax < k1) & (np.abs(j_ax - jc) <= 14) & (np.abs(i_ax - ic) <= 2.6)
            msk[blk & (msk == 0)] = n // 2 + 1
    canal = (np.abs(j_ax - (jc + 22)) <= 3) & (k_ax >= 10) & (k_ax < 88) & (np.abs(i_ax - ic) <= 1.5)
    msk[canal & (msk == 0)] = 100
    noise = lambda: rng.normal(0, 0.05, msk.shape)
    t2 = noise() + np.where((msk >= 1) & (msk <= 99), 0.5, 0) + np.where(msk >= 200, 0.9, 0) + np.where(msk == 100, 0.3, 0)
    t1 = noise() + np.where((msk >= 1) & (msk <= 99), 0.7, 0) + np.where(msk >= 200, 0.35, 0) + np.where(msk == 100, 0.2, 0)
    return t2.astype(np.float32), t1.astype(np.float32), msk


def to_image(arr: np.ndarray, orientation: str) -> sitk.Image:
    """LPS-array -> SimpleITK image stored in a different orientation (same physical content)."""
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(SPACING)
    img.SetOrigin((10.0, -20.0, 30.0))
    return sitk.DICOMOrient(img, orientation) if orientation != "LPS" else img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output raw directory")
    ap.add_argument("--n", type=int, default=6, help="number of patients")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    ov, gr = [], []
    n_val_patients = 2
    for pid in range(1, args.n + 1):
        t2, t1, msk = build_volume(rng)
        orient = ORIENTATIONS[(pid - 1) % len(ORIENTATIONS)]
        sitk.WriteImage(to_image(t2, orient), str(out / "images" / f"{pid}_t2.mha"))
        sitk.WriteImage(to_image(msk, orient), str(out / "masks" / f"{pid}_t2.mha"))
        subset = "validation" if pid > args.n - n_val_patients else "training"
        series = ["t2"]
        if pid != 2:  # patient 2 has no T1
            sitk.WriteImage(to_image(t1, orient), str(out / "images" / f"{pid}_t1.mha"))
            sitk.WriteImage(to_image(msk, orient), str(out / "masks" / f"{pid}_t1.mha"))
            series.append("t1")
        for s in series:
            ov.append({"new_file_name": f"{pid}_{s}", "subset": subset, "Manufacturer": rng.choice(["Siemens", "Philips"]),
                       "MagneticFieldStrength": float(rng.choice([1.5, 3.0]))})
        for k in range(1, 6):
            gr.append({"Patient": pid, "IVD label": k, "Modic": int(rng.integers(0, 4)),
                       "UP endplate": int(rng.integers(0, 2)), "LOW endplate": int(rng.integers(0, 2)),
                       "Spondylolisthesis": int(rng.integers(0, 2)), "Disc herniation": int(rng.integers(0, 2)),
                       "Disc narrowing": int(rng.integers(0, 2)), "Disc bulging": int(rng.integers(0, 2)),
                       "Pfirrman grade": int(rng.integers(1, 6))})
    pd.DataFrame(ov).to_csv(out / "overview.csv", index=False)
    pd.DataFrame(gr).to_csv(out / "radiological_gradings.csv", index=False)
    print(f"wrote {args.n} synthetic patients to {out}")


if __name__ == "__main__":
    main()
