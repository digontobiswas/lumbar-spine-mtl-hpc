"""SPIDER pre-processing: LPS re-orientation, 0.6 mm in-plane resampling, T1->T2 grid, canvas, normalisation."""
from __future__ import annotations

import json
import math
import shutil
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk

INPLANE_MM = 0.6
PCT_LO, PCT_HI = 0.5, 99.5


# ----------------------------------------------------------------------------- file discovery
def _kind_of(path: Path) -> Optional[str]:
    """'images' or 'masks' depending on the nearest such ancestor directory."""
    for parent in path.parents:
        if parent.name.lower() in ("images", "masks"):
            return parent.name.lower()
    return None


def find_series(raw_dir: Path) -> Dict[int, Dict[str, Dict[str, Path]]]:
    """Recursively index `<id>_t1.mha` / `<id>_t2.mha` / `<id>_t2_SPACE.mha`.

    Returns {patient: {"t1"|"t2"|"t2_SPACE": {"img": Path, "msk": Path}}}.
    """
    found: Dict[int, Dict[str, Dict[str, Path]]] = {}
    for path in sorted(Path(raw_dir).rglob("*.mha")):
        parts = path.stem.split("_")
        if len(parts) == 3 and parts[1:] == ["t2", "SPACE"] and parts[0].isdigit():
            parts = [parts[0], "t2_SPACE"]          # opt-in sequence (see run_preprocess(sequence=...))
        if len(parts) != 2 or parts[1] not in ("t1", "t2", "t2_SPACE") or not parts[0].isdigit():
            continue
        kind = _kind_of(path)
        if kind is None:
            continue
        key = "img" if kind == "images" else "msk"
        found.setdefault(int(parts[0]), {}).setdefault(parts[1], {})[key] = path
    return found


def find_file(raw_dir: Path, name: str) -> Optional[Path]:
    """First file called `name` below raw_dir."""
    hits = sorted(Path(raw_dir).rglob(name))
    return hits[0] if hits else None


# ----------------------------------------------------------------------------- geometry
def to_lps(img: sitk.Image) -> sitk.Image:
    """Re-orient to LPS: numpy axes become [k (I->S), j (A->P), i (R->L)]; sagittal index = i (last axis)."""
    return sitk.DICOMOrient(img, "LPS")


def resample_inplane(img: sitk.Image, mm: float, interp: int) -> sitk.Image:
    """Resample j and k axes to `mm` spacing, keeping the i spacing, origin and direction."""
    sp, size = img.GetSpacing(), img.GetSize()
    new_sp = (sp[0], mm, mm)
    new_size = tuple(int(math.ceil(round(size[a] * sp[a] / new_sp[a], 4))) for a in range(3))
    return sitk.Resample(img, new_size, sitk.Transform(), interp, img.GetOrigin(), new_sp,
                         img.GetDirection(), 0.0, img.GetPixelID())


def resample_like(img: sitk.Image, ref: sitk.Image) -> sitk.Image:
    """Linear physical-space resampling onto `ref` (default value 0), no registration."""
    return sitk.Resample(img, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)


def to_sagittal_stack(arr_kji: np.ndarray) -> np.ndarray:
    """[k, j, i] -> (n_sag, H, W) with H = k flipped (row 0 superior) and W = j (anterior->posterior)."""
    return np.ascontiguousarray(np.transpose(arr_kji, (2, 0, 1))[:, ::-1, :])


def _fit_axis(size: int, canvas: int) -> Tuple[slice, slice, int]:
    """Centre pad/crop of one axis: (dst slice, src slice, signed offset). Offset>0 = pad, <0 = crop."""
    if size <= canvas:
        before = (canvas - size) // 2
        return slice(before, before + size), slice(0, size), before
    start = (size - canvas) // 2
    return slice(0, canvas), slice(start, start + canvas), -start


def center_fit(vol: np.ndarray, canvas: int, pad_value: float) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Centre-pad/crop the last two axes of (n, H, W) to canvas x canvas. Returns (array, (row_off, col_off))."""
    out = np.full((vol.shape[0], canvas, canvas), pad_value, dtype=vol.dtype)
    dr, sr, orow = _fit_axis(vol.shape[1], canvas)
    dc, sc, ocol = _fit_axis(vol.shape[2], canvas)
    out[:, dr, dc] = vol[:, sr, sc]
    return out, (orow, ocol)


def normalise_volume(vol: np.ndarray) -> np.ndarray:
    """Clip at the 0.5/99.5 percentiles of the volume's voxels, then z-score."""
    lo, hi = np.percentile(vol, [PCT_LO, PCT_HI])
    clipped = np.clip(vol, lo, hi)
    return (clipped - clipped.mean()) / max(float(clipped.std()), 1e-6)


# ----------------------------------------------------------------------------- one series
def standardize_series(t2_img: sitk.Image, t2_msk: sitk.Image, t1_img: Optional[sitk.Image],
                       canvas: int = 512, inplane_mm: float = INPLANE_MM) -> Dict[str, Any]:
    """Run the full geometric + intensity pipeline on in-memory SimpleITK images.

    Judgement call: the percentile clip / z-score statistics use the resampled volume's own voxels
    (before canvas padding) so that the padding does not influence them; the padding value for images
    is then the minimum of the normalised volume.
    """
    t2 = to_lps(sitk.Cast(t2_img, sitk.sitkFloat32))
    msk = to_lps(sitk.Cast(t2_msk, sitk.sitkUInt16))
    t2_r = resample_inplane(t2, inplane_mm, sitk.sitkLinear)
    msk_r = resample_inplane(msk, inplane_mm, sitk.sitkNearestNeighbor)
    t2_vol = normalise_volume(to_sagittal_stack(sitk.GetArrayFromImage(t2_r)).astype(np.float32))
    t2_fit, (orow, ocol) = center_fit(t2_vol, canvas, float(t2_vol.min()))
    msk_fit, _ = center_fit(to_sagittal_stack(sitk.GetArrayFromImage(msk_r)), canvas, 0)

    n = t2_fit.shape[0]
    img = np.zeros((n, 2, canvas, canvas), dtype=np.float16)
    img[:, 0] = t2_fit
    has_t1 = t1_img is not None
    if has_t1:
        t1 = resample_like(to_lps(sitk.Cast(t1_img, sitk.sitkFloat32)), t2_r)
        t1_vol = normalise_volume(to_sagittal_stack(sitk.GetArrayFromImage(t1)).astype(np.float32))
        t1_fit, _ = center_fit(t1_vol, canvas, float(t1_vol.min()))
        img[:, 1] = t1_fit
    sx = float(t2_r.GetSpacing()[0])
    labels = sorted(int(v) - 200 for v in np.unique(msk_fit) if v >= 200)
    meta = {"spacing_mm": [sx, inplane_mm, inplane_mm], "n_sag": int(n), "has_t1": bool(has_t1),
            "offsets": {"row": int(orow), "col": int(ocol)}, "original_size": [int(s) for s in t2_img.GetSize()],
            "canvas": int(canvas), "disc_labels": labels}
    return {"img": img, "msk": msk_fit.astype(np.uint16), "meta": meta}


def _save_qc(out_dir: Path, pid: int, img: np.ndarray, msk: np.ndarray) -> None:
    """Mid-sagittal QC PNG with the IVD overlay (silently skipped without matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    mid = img.shape[0] // 2
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img[mid, 0].astype(np.float32), cmap="gray")
    ax.imshow(np.ma.masked_where(msk[mid] < 200, msk[mid] >= 200), cmap="autumn", alpha=0.5)
    ax.set_axis_off()
    (out_dir / "qc").mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "qc" / f"{pid}_t2.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def process_patient(task: Tuple[int, Dict[str, Dict[str, str]], str, int, Dict[str, Any]]) -> str:
    """Worker: process one patient's T2 (+T1) series and write the three output files."""
    pid, files, out_str, canvas, info = task
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    out = Path(out_str)
    series = out / "series"
    series.mkdir(parents=True, exist_ok=True)
    meta_path = series / f"{pid}_meta.json"
    if meta_path.exists():
        return f"[skip] {pid}_t2 already processed"
    t2_img = sitk.ReadImage(str(files["t2"]["img"]))
    t2_msk = sitk.ReadImage(str(files["t2"]["msk"]))
    t1_img = sitk.ReadImage(str(files["t1"]["img"])) if "t1" in files and "img" in files["t1"] else None
    res = standardize_series(t2_img, t2_msk, t1_img, canvas)
    np.save(series / f"{pid}_img.npy", res["img"])
    np.save(series / f"{pid}_msk.npy", res["msk"])
    meta = dict(res["meta"], **info)
    _save_qc(out, pid, res["img"], res["msk"])
    with open(meta_path, "w") as fh:  # written last: marks the series as done
        json.dump(meta, fh, indent=2)
    return (f"[ok] {pid}_t2 sag={meta['n_sag']} has_t1={meta['has_t1']} "
            f"spacing={[round(s, 3) for s in meta['spacing_mm']]} discs={len(meta['disc_labels'])}")


def run_preprocess(raw_dir: str, out_dir: str, workers: int = 4, canvas: int = 512, sequence: str = "t2",
                   fallback: str = "t1") -> int:
    """Pre-process every patient with a reference series (resumable). Returns the number of patients.

    SPIDER has 218 patients: 210 with a T2 series, 6 with only T1, 2 with only T2-SPACE. With
    `fallback="t1"` (default) the 6 T1-only patients use their T1 series as the reference image (no separate T1
    channel), giving 216 patients = official 150/27/39. `fallback="t2_SPACE"` or `"none"` change that. The
    sequence actually used is stored as `ref_sequence` in the meta file.

    `sequence="t2_SPACE"` uses the T2-SPACE series as the reference (in place of T2) for the sequence-transfer
    evaluation; outputs keep the `<id>_img.npy` naming, so point `data.root` at that output directory.
    """
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = find_series(raw)
    overview_path = find_file(raw, "overview.csv")
    grad_path = find_file(raw, "radiological_gradings.csv")
    if overview_path is None or grad_path is None:
        raise FileNotFoundError("overview.csv / radiological_gradings.csv not found below " + str(raw))
    overview = pd.read_csv(overview_path)
    rows = {str(r["new_file_name"]): r for _, r in overview.iterrows()}
    tasks = []
    for pid in sorted(index):
        files = index[pid]
        ref = sequence
        has = lambda q: q in files and {"img", "msk"} <= set(files[q])
        if not has(ref) and sequence == "t2" and fallback in ("t1", "t2_SPACE") and has(fallback):
            ref = fallback
        if not has(ref):
            continue
        files = dict(files, t2=files[ref])
        if ref == "t1":
            files.pop("t1")        # the T1 series is the reference here, not an extra channel
        row = rows.get(f"{pid}_{ref}")
        info = {"patient": pid, "series_id": f"{pid}_{ref}", "ref_sequence": ref,
                "subset": str(row["subset"]) if row is not None and "subset" in row else "training",
                "manufacturer": str(row["Manufacturer"]) if row is not None and "Manufacturer" in row else "",
                "field_strength": (float(row["MagneticFieldStrength"])
                                   if row is not None and "MagneticFieldStrength" in row else float("nan"))}
        tasks.append((pid, {k: {a: str(b) for a, b in v.items()} for k, v in files.items()}, str(out), canvas, info))
    n_fb = sum(1 for t in tasks if t[4]["ref_sequence"] != sequence)
    print(f"preprocess: {len(tasks)} patients ({n_fb} via {fallback} fallback), workers={workers}, canvas={canvas}", flush=True)
    if workers > 1:
        with Pool(workers) as pool:
            for line in pool.imap_unordered(process_patient, tasks):
                print(line, flush=True)
    else:
        for task in tasks:
            print(process_patient(task), flush=True)
    shutil.copy(overview_path, out / "overview.csv")
    shutil.copy(grad_path, out / "radiological_gradings.csv")
    return len(tasks)
