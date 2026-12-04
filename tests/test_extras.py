"""Tests: calibration, FLOP counter, corruptions, baselines, collect_results on fake eval dirs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spinemtl.data.labels import PATH_NAMES  # noqa: E402
from spinemtl.engine import calibration as CAL  # noqa: E402
from spinemtl.engine import corruptions as K  # noqa: E402
from spinemtl.engine import efficiency as E  # noqa: E402
from spinemtl.engine.collect import collect  # noqa: E402
from spinemtl.models.baselines import BaselineUNet  # noqa: E402


def test_ece_hand_computed_and_temperature():
    # bins (width .1): .1 -> |0-.1|, .9 -> |1-.9|, .8 -> |1-.8|, .2 -> |0-.2| ; ECE = (.1+.1+.2+.2)/4
    p, y = [0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]
    assert CAL.ece(p, y) == pytest.approx(0.15)
    assert CAL.brier(p, y) == pytest.approx((0.01 + 0.01 + 0.04 + 0.04) / 4)
    assert CAL.ece([1.0, 1.0], [1, 1]) == pytest.approx(0.0)
    # over-confident wrong predictions need T > 1; perfectly calibrated-ish data stays near 1
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.01, 0.99, 400)
    lab = (rng.random(400) < 0.5 * conf + 0.25).astype(int)           # weaker than predicted -> overconfident
    t = CAL.fit_temperature(conf, lab)
    assert t > 1.2 and CAL.ece(CAL.apply_temperature(conf, t), lab) < CAL.ece(conf, lab)
    assert len(CAL.reliability_bins(conf, lab, 10)) == 10


def test_conv_flop_counter_hand_computed():
    conv = torch.nn.Conv2d(3, 8, 3, padding=1)
    macs = E.count_macs(lambda: conv(torch.zeros(1, 3, 16, 16)), conv)
    assert macs == 16 * 16 * 8 * 3 * 3 * 3                               # H*W*Cout*Cin*k*k = 55296
    lin = torch.nn.Linear(10, 4)
    assert E.count_macs(lambda: lin(torch.zeros(5, 10)), lin) == 5 * 10 * 4


@pytest.mark.parametrize("name", list(K.CORRUPTIONS))
def test_corruptions_keep_shape_and_dtype(name):
    a = np.random.default_rng(0).normal(size=(2, 2, 32, 32)).astype(np.float16)
    b = K.CORRUPTIONS[name](a)
    assert b.shape == a.shape and b.dtype == a.dtype and np.isfinite(b.astype(np.float32)).all()
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("kind", ["unet", "attunet", "unetpp"])
def test_baselines_forward(kind):
    net = BaselineUNet(kind, 10, 2, [8, 16, 16, 32, 32, 32])
    out = net(torch.randn(1, 10, 64, 64))
    assert out["logits"].shape == (1, 2, 64, 64) and len(out["ds"]) == 3 and out["boundary"].shape == (1, 1, 64, 64)


def _fake_eval(root: Path, name: str, dice_shift: float, seed: int, uni: bool = True):
    d = root / (f"{name}_uni6" if uni else f"{name}_s4") / "eval_t2"
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n = 12
    dice = np.clip(0.8 + dice_shift + rng.normal(0, 0.02, n), 0, 1)
    ser = pd.DataFrame({"series_id": [f"{i}_t2" for i in range(n)], "patient_id": range(n), "manufacturer": ["A", "B"] * 6,
                        "field_strength": [1.5, 3.0] * 6, "dice_ivd": dice, "hd95_ivd": 4 - dice_shift * 10 + rng.random(n),
                        "assd_ivd": 1.0 + rng.random(n), "ivd_instance_dice": dice - 0.05, "ivd_detected": 1.0, "ap50_disc": dice})
    ser.to_csv(d / "test_segmentation_per_series.csv", index=False)
    rows = []
    for pid in range(n):
        for k in range(1, 6):
            r = {"series_id": f"{pid}_t2", "patient_id": pid, "disc": k, "pfirr_true": int(rng.integers(1, 6)), "level_true": k - 1}
            r["pfirr_pred"] = r["pfirr_true"] if rng.random() < 0.6 + dice_shift else int(rng.integers(1, 6))
            r["level_pred"] = k - 1
            for j, nm in enumerate(PATH_NAMES):
                y = int(rng.random() < 0.4)
                r[f"y_{nm}"], r[f"p_{nm}"] = y, float(np.clip(0.5 + (y - 0.5) * (0.6 + dice_shift) + rng.normal(0, 0.2), 0.01, 0.99))
            for g in range(1, 6):
                r[f"pg_{g}"] = 0.2
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(d / "test_discs_oracle.csv", index=False)
    df.to_csv(d / "val_discs_oracle.csv", index=False)
    pd.DataFrame({"series_id": ser.series_id, "patient_id": ser.patient_id, "disc": 1, "dice": dice, "pfirrmann": 3, "voxels": 10}
                 ).to_csv(d / "test_segmentation_per_disc.csv", index=False)
    summ = {"segmentation": {"dice_ivd_mean": float(dice.mean()), "hd95_ivd_mean": float(ser.hd95_ivd.mean()),
                             "assd_ivd_mean": 1.5, "ivd_instance_dice_mean": 0.7, "detection_rate_mean": 1.0},
            "clinical_oracle": {"mean_auroc": 0.8 + dice_shift, "pfirrmann_qwk": 0.5, "level_acc": 0.9, "pfirrmann_acc": 0.5,
                                "pfirrmann_mae": 0.6}}
    if uni:
        summ["detection"] = {"ap50_disc": 0.9 + dice_shift, "ap50_95_disc": 0.6, "map50": 0.8, "map50_95": 0.5,
                             "disc_detection_rate_3d": 0.95}
        summ["report_oracle"] = {"field_acc_macro": 0.7 + dice_shift, "exact_match": 0.1, "bleu4": 0.5, "rouge_l": 0.6}
        text = "Disc 1: Pfirrmann grade 2. Modic change."
        json.dump([{"pid": i, "reference": text, "oracle": text, "e2e": text, "ref_fields": {"1": {"pfirrmann": 2, "modic": 1}}}
                   for i in range(4)], open(d / "test_reports.json", "w"))
        json.dump({"params": {"total": 1_000_000}, "gmacs": 10.0, "gflops": 20.0, "latency_ms_per_slice": 5.0,
                   "latency_s_per_series": 0.1, "peak_gpu_memory_mb": None}, open(d / "efficiency.json", "w"))
        json.dump({"clean": {"dice_mean": 0.8}, "noise_0.1": {"dice_mean": 0.7}}, open(d / "robustness.json", "w"))
    json.dump(summ, open(d / "test_summary.json", "w"))


def test_collect_results_on_fake_eval_dirs(tmp_path):
    runs = tmp_path / "runs"
    _fake_eval(runs, "uni", 0.0, 0)
    _fake_eval(runs, "uni_notext", -0.03, 1)
    _fake_eval(runs, "uni__seed1", 0.0, 2)
    _fake_eval(runs, "uni__seed2", 0.01, 3)
    _fake_eval(runs, "full", -0.05, 4, uni=False)
    info = collect(runs, tmp_path / "results", "uni", n_boot=50)
    out = tmp_path / "results"
    assert {"uni", "uni_notext", "mtnet_full"} <= set(info["models"])
    table = pd.read_csv(out / "ablation_table.csv")
    assert {"dice", "hd95", "ap50_disc", "mean_auroc", "pfirrmann_qwk", "level_acc", "report_field_acc", "dice_delta_vs_ref",
            "dice_ci_lo", "p_dice_holm"} <= set(table.columns)
    assert float(table.loc[table.model == "uni_notext", "dice_delta_vs_ref"].iloc[0]) < 0
    assert float(table.loc[table.model == "uni_notext", "p_dice_holm"].iloc[0]) < 0.05
    for f in ("tab_ablation_spineuni.tex", "tab_main_segmentation.tex", "tab_classification.tex", "tab_report.tex",
              "tab_detection.tex", "tab_efficiency.tex", "tab_robustness.tex", "tab_calibration.tex", "tab_cv_seed.tex",
              "tab_topsis.tex", "topsis_ranking.csv", "significance.csv", "calibration.csv", "subgroups.csv", "cv_seed_summary.csv"):
        assert (out / f).exists(), f
    tex = (out / "tab_ablation_spineuni.tex").read_text()
    assert "\\toprule" in tex and "uni\\_notext" in tex and "$^{" in tex
    cv = pd.read_csv(out / "cv_seed_summary.csv")
    assert cv.loc[0, "n_runs"] == 2 and cv.loc[0, "dice_sd"] >= 0
