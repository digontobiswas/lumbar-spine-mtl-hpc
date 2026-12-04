"""End-to-end smoke test on synthetic data (CPU) plus focused unit tests."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spinemtl.config import load_config  # noqa: E402
from spinemtl.data.preprocess import to_lps  # noqa: E402
from spinemtl.engine import metrics as M  # noqa: E402
from spinemtl.losses.clinical import corn_decode, corn_loss  # noqa: E402
from spinemtl.models.multitask import SpineMTNet  # noqa: E402
from spinemtl.models.regions import GTRegions  # noqa: E402

ENV = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")


def run(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    """Run a python3 command line in a subprocess and fail loudly with its output."""
    proc = subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, capture_output=True, text=True)
    assert proc.returncode == 0, f"command failed: {args}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    """Synthetic raw data -> preprocess (canvas 128) -> splits (n_val 1)."""
    ws = tmp_path_factory.mktemp("synthetic")
    run("tools/make_synthetic.py", "--out", str(ws / "raw"), "--n", "6")
    run("tools/preprocess.py", "--raw", str(ws / "raw"), "--out", str(ws / "processed"), "--canvas", "128", "--workers", "2")
    run("tools/make_splits.py", "--processed", str(ws / "processed"), "--out", str(ws / "splits.json"), "--n_val", "1")
    return ws


# ----------------------------------------------------------------------------- unit tests
@pytest.mark.parametrize("orientation", ["LPS", "RAS", "RPI", "LAS"])
def test_lps_reorientation_sagittal_last_axis(orientation):
    """After LPS re-orientation the numpy array is [k, j, i] with the sagittal index last, whatever the storage."""
    rng = np.random.default_rng(0)
    arr = rng.random((9, 7, 5)).astype(np.float32)           # [k, j, i], 5 sagittal slices
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((3.0, 0.9, 0.9))
    stored = sitk.DICOMOrient(img, orientation) if orientation != "LPS" else img
    back = sitk.GetArrayFromImage(to_lps(stored))
    assert back.shape == (9, 7, 5)
    np.testing.assert_allclose(back, arr, atol=1e-6)


def test_corn_decoding_and_loss():
    logits = torch.tensor([[20.0, 20.0, -20.0, -20.0], [-20.0, 20.0, 20.0, 20.0], [20.0, 20.0, 20.0, 20.0]])
    grade, expected = corn_decode(logits)
    assert grade.tolist() == [3, 1, 5]
    assert torch.allclose(expected, torch.tensor([3.0, 1.0, 5.0]), atol=1e-3)
    # perfectly confident, correct logits -> ~0 loss; a wrong label is penalised; y<=0 is ignored
    assert float(corn_loss(logits, torch.tensor([3, 1, 5]))) < 1e-3
    assert float(corn_loss(logits, torch.tensor([1, 5, 1]))) > 5.0
    assert corn_loss(logits, torch.tensor([-1, -1, -1])) is None


def test_segmentation_metrics_perfect_prediction():
    gt = np.zeros((4, 40, 40), dtype=np.int64)
    gt[:, 5:15, 5:15] = 1
    gt[:, 25:35, 20:30] = 2
    cc, _ = M.components_3d(gt > 0)
    hd, assd = M.hd95_assd(gt > 0, gt > 0, (3.0, 0.6, 0.6))
    inst_dice, det, _ = M.instance_metrics(cc, gt)
    assert M.dice(gt > 0, gt > 0) == 1.0 and hd == 0.0 and assd == 0.0 and inst_dice == 1.0 and det == 1.0


def test_splits_disjoint_and_counts(workspace):
    splits = json.load(open(workspace / "splits.json"))
    assert {"official", "fold0", "fold4"} <= set(splits)
    for name, sp in splits.items():
        assert not (set(sp["train"]) & set(sp["val"])) and not (set(sp["train"]) & set(sp["test"]))
        assert not (set(sp["val"]) & set(sp["test"])), name
    off = splits["official"]
    assert (len(off["train"]), len(off["val"]), len(off["test"])) == (3, 1, 2)


def test_preprocess_outputs(workspace):
    series = workspace / "processed" / "series"
    img = np.load(series / "2_img.npy")                      # patient 2 has no T1
    msk = np.load(series / "2_msk.npy")
    meta = json.load(open(series / "2_meta.json"))
    assert img.dtype == np.float16 and img.shape == (6, 2, 128, 128) and msk.shape == (6, 128, 128)
    assert msk.dtype == np.uint16 and meta["has_t1"] is False and not img[:, 1].any()
    assert meta["spacing_mm"][1:] == [0.6, 0.6] and set(np.unique(msk)) >= {0, 100, 201, 205}
    assert abs(float(img[:, 0].astype(np.float32).mean())) < 0.5


def test_dtf_refuses_gt_regions_at_inference():
    cfg = load_config(str(ROOT / "configs/stage3_joint.yaml"), [str(ROOT / "configs/debug_cpu.yaml")])
    model = SpineMTNet(cfg).eval()
    x = torch.randn(1, 6, 64, 64)
    gt = GTRegions(torch.zeros(1, 64, 64, dtype=torch.long), torch.zeros(1, 10, dtype=torch.long),
                   torch.zeros(1, 10, dtype=torch.bool))
    with pytest.raises(AssertionError):
        model(x, gt_regions=gt, mode="infer")
    out = model(x, mode="infer")                              # predicted regions only: fine
    assert out["final"].shape == (1, 2, 64, 64)


@pytest.mark.parametrize("tool", ["train.py", "evaluate.py", "run_experiment.py", "preprocess.py",
                                  "make_splits.py", "make_synthetic.py", "compare.py"])
def test_tool_help(tool):
    assert "usage" in run(f"tools/{tool}", "--help").stdout.lower()


# ----------------------------------------------------------------------------- end to end
@pytest.mark.parametrize("name,extra", [("smoke", []), ("smoke_anat", ["data.seg_target=anatomy"])])
def test_end_to_end(workspace, name, extra):
    """S1 -> S2 -> S3 -> S4 -> evaluation (refined + coarse) for the full model and the anatomy ablation."""
    runs = workspace / "runs"
    sets = [f"data.root={workspace / 'processed'}", f"data.splits_json={workspace / 'splits.json'}",
            f"output_dir={runs}", *extra]
    cmd = ["tools/run_experiment.py", "--name", name, "--extra_config", "configs/debug_cpu.yaml", "--set", *sets]
    run(*cmd)
    for stage in ("s1", "s2", "s3", "s4"):
        d = runs / f"{name}_{stage}"
        assert (d / "best.pt").exists() and (d / "DONE").exists() and (d / "history.csv").exists()
        assert (d / "config.json").exists() and (d / "log.txt").exists()
    cfg = json.load(open(runs / f"{name}_s4" / "config.json"))
    assert cfg["data"]["seg_target"] == ("anatomy" if extra else "ivd")
    for sub in ("eval_t2", "eval_t2_coarse"):
        ev = runs / f"{name}_s4" / sub
        for f in ("test_summary.json", "val_summary.json", "test_segmentation_per_series.csv",
                  "test_segmentation_per_disc.csv", "test_discs_oracle.csv", "test_discs_e2e.csv"):
            assert (ev / f).exists(), f
        summ = json.load(open(ev / "test_summary.json"))
        seg = summ["segmentation"]
        assert summ["segmentation"]["n_series"] == 2
        for key in ("dice_ivd_mean", "ivd_instance_dice_mean", "detection_rate_mean"):
            assert math.isfinite(seg[key]) and 0.0 <= seg[key] <= 1.0, key
        assert len(seg["dice_ivd_ci95"]) == 2 and all(math.isfinite(v) for v in seg["dice_ivd_ci95"])
        oracle = summ["clinical_oracle"]
        assert oracle["n_discs"] == 10
        for key in ("pfirrmann_qwk", "level_acc", "clinical_score"):
            assert math.isfinite(oracle[key]), key
    # resumable: a second invocation skips every finished stage
    again = run(*cmd)
    assert again.stdout.count("[skip]") == 4
