"""SpineUni tests (CPU, synthetic data, learned-text fallback): unit tests + end-to-end staged run."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spinemtl.config import load_config  # noqa: E402
from spinemtl.data import report as R  # noqa: E402
from spinemtl.engine import uni_metrics as UM  # noqa: E402
from spinemtl.losses.uni import giou, cxcywh_to_xyxy  # noqa: E402
from spinemtl.models.spineuni import SpineUni  # noqa: E402
from spinemtl.models.spineuni.former import make_attn_mask  # noqa: E402
from spinemtl.models.spineuni.matcher import hungarian_match  # noqa: E402

ENV = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
DEBUG = [str(ROOT / "configs/uni_debug_cpu.yaml")]


def run(*args: str) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert proc.returncode == 0, f"command failed: {args}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    ws = tmp_path_factory.mktemp("uni_synth")
    run("tools/make_synthetic.py", "--out", str(ws / "raw"), "--n", "6")
    run("tools/preprocess.py", "--raw", str(ws / "raw"), "--out", str(ws / "processed"), "--canvas", "128", "--workers", "2")
    run("tools/make_splits.py", "--processed", str(ws / "processed"), "--out", str(ws / "splits.json"), "--n_val", "1")
    return ws


# ----------------------------------------------------------------------------- unit tests
def test_report_roundtrip_and_tokens():
    fields = {2: {"pfirrmann": 3, "modic": 0, "up_endplate": 0, "low_endplate": 1, "spondylolisthesis": 0,
                  "herniation": 1, "narrowing": 0, "bulging": 1},
              1: {"pfirrmann": 4, "modic": 1, "up_endplate": 1, "low_endplate": 0, "spondylolisthesis": 0,
                  "herniation": 0, "narrowing": 1, "bulging": 1},
              4: {"pfirrmann": 5}, 5: {"herniation": 1}}
    text = R.build_report(fields)
    assert text.startswith("Disc 1: Pfirrmann grade 4. Modic change. Upper endplate change. No lower endplate change.")
    assert "Disc 5: Disc herniation." in text
    assert R.parse_report(text) == fields
    ids = R.encode(text)
    assert ids[0] == R.BOS_ID and ids[-1] == R.EOS_ID and R.SEP_ID in ids
    assert R.decode(ids) == text and max(ids) < len(R.VOCAB)
    worst = {k: {"pfirrmann": 5, **{n: 0 for n in R.PATH_NAMES}} for k in range(1, 8)}
    assert len(R.encode(R.build_report(worst))) <= 256            # a 7-disc all-negative report fits max_len
    acc = R.field_accuracy([fields], [fields])
    assert acc["field_acc_macro"] == 1.0 and acc["exact_match"] == 1.0


def test_hungarian_toy_giou_and_ap():
    # 3 queries, 2 targets: the identical-box queries must be chosen
    boxes = torch.tensor([[0.2, 0.2, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9]])
    logits = torch.zeros(3, 4)
    t_box = torch.tensor([[0.7, 0.7, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]])
    q, t = hungarian_match(logits, boxes, None, torch.tensor([0, 0]), t_box, None)
    assert dict(zip(t.tolist(), q.tolist())) == {0: 1, 1: 0}
    b = cxcywh_to_xyxy(t_box)
    g, iou = giou(b, b)
    assert torch.allclose(g, torch.ones(2)) and torch.allclose(iou, torch.ones(2))
    gts = {0: np.array([[0.1, 0.1, 0.4, 0.4]]), 1: np.array([[0.5, 0.5, 0.9, 0.9]])}
    dets = [(0, 0.9, gts[0][0]), (1, 0.8, gts[1][0])]
    assert UM.average_precision(dets, gts, 0.5) == pytest.approx(1.0)
    assert UM.average_precision([(0, 0.9, np.array([0.6, 0.6, 0.7, 0.7]))], gts, 0.5) == 0.0
    m = UM.detection_metrics({0: dets}, {0: gts})
    assert m["ap50_disc"] == pytest.approx(1.0) and math.isnan(m["ap50_vertebra"])


def _tiny_model(extra=()):
    cfg = load_config(str(ROOT / "configs/uni_s5_joint.yaml"), DEBUG, ["data.seg_target=ivd", *extra])
    return SpineUni(cfg), cfg


def test_masked_attention_uses_detached_masks():
    logits = torch.randn(1, 4, 8, 8, requires_grad=True)
    assert not make_attn_mask(logits, (4, 4)).requires_grad
    model, _ = _tiny_model()
    model.train()
    out = model(torch.randn(2, 10, 64, 64), task=1)
    assert model.former.last_mask_requires_grad and not any(model.former.last_mask_requires_grad)
    assert out["q"]["layers"][-1]["masks"].shape[-2:] == (32, 32)
    # the former can still be trained (grads reach the backbone only through features)
    (out["q"]["layers"][-1]["logits"].sum() + out["q"]["layers"][-1]["masks"].mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters())


def test_aux_grad_scale_zero_detaches_backbone():
    model, _ = _tiny_model(["model.aux_grad_scale=0.0"])
    out = model(torch.randn(2, 10, 64, 64), task=1)
    out["q"]["layers"][-1]["logits"].sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())


def test_text_fallback_without_cache():
    model, _ = _tiny_model(["text.encoder=t5", "text.cache_dir=/nonexistent_cache"])
    assert not model.text.uses_t5                    # falls back to learned task embeddings, no download
    tok, mask = model.text.tokens(1, 3)
    assert tok.shape[0] == 3 and bool(mask.all())


def test_tools_help():
    for tool in ("run_uni.py", "evaluate.py"):
        assert "usage" in run(f"tools/{tool}", "--help").stdout.lower()


# ----------------------------------------------------------------------------- end to end
def _sets(ws: Path, runs: Path):
    return [f"data.root={ws / 'processed'}", f"data.splits_json={ws / 'splits.json'}", f"output_dir={runs}"]


def test_end_to_end_all_stages_and_seg_only(workspace):
    runs = workspace / "runs"
    base = ["tools/run_uni.py", "--extra_config", *DEBUG, "--set", *_sets(workspace, runs)]
    run(*base[:1], "--name", "smoke_uni", *base[1:])
    for k in range(1, 7):
        d = runs / f"smoke_uni_uni{k}"
        assert (d / "best.pt").exists() and (d / "DONE").exists() and (d / "config.json").exists(), d
        assert (d / "env.json").exists()
    ev = runs / "smoke_uni_uni6" / "eval_t2"
    for f in ("test_summary.json", "val_summary.json", "test_segmentation_per_series.csv",
              "test_segmentation_per_disc.csv", "test_discs_oracle.csv", "test_discs_e2e.csv", "test_reports.json"):
        assert (ev / f).exists(), f
    summ = json.load(open(ev / "test_summary.json"))
    seg = summ["segmentation"]
    assert summ["fusion"] in ("dense", "max", "avg") and seg["n_series"] == 2
    for v in ("dense", "query", "max", "avg"):
        assert 0.0 <= seg["by_variant"][v]["dice_ivd_mean"] <= 1.0
    assert 0.0 <= seg["dice_ivd_mean"] <= 1.0
    for key in ("map50_95", "ap50_disc"):
        assert key in summ["detection"]
    assert summ["clinical_oracle"]["n_discs"] > 0 and math.isfinite(summ["clinical_oracle"]["clinical_score"])
    rep = summ["report_oracle"]
    for key in ("field_acc_macro", "exact_match", "bleu4", "rouge_l"):
        assert math.isfinite(rep[key]), key
    eff = json.load(open(ev / "efficiency.json"))
    assert eff["gmacs"] > 0 and eff["params"]["total"] > 0 and eff["latency_ms_per_slice"] > 0
    # extra evaluations: robustness corruptions + sequence transfer (T1 through the T2 channels)
    run("tools/evaluate.py", "--uni", "--ckpt", str(runs / "smoke_uni_uni6" / "best.pt"), "--robustness", "--sequence", "t1",
        "--set", *_sets(workspace, runs))
    rob = json.load(open(runs / "smoke_uni_uni6" / "eval_t1" / "robustness.json"))
    assert {"clean", "noise_0.1", "ghosting"} <= set(rob) and all(math.isfinite(v["dice_mean"]) for v in rob.values())
    assert (runs / "smoke_uni_uni6" / "eval_t1" / "test_summary.json").exists()
    # file-based figures
    run("tools/make_figures.py", "--runs", str(runs), "--name", "smoke_uni", "--out", str(workspace / "figs"),
        "--only", "curves", "confusion", "reliability", "boxplots", "reports")
    assert (workspace / "figs" / "pfirrmann_confusion.pdf").exists() and (workspace / "figs" / "example_reports.png").exists()
    # single-task control with the same recipe
    run("tools/run_uni.py", "--name", "smoke_segonly", "--seg_only", "--extra_config", *DEBUG, "--set", *_sets(workspace, runs))
    sg = json.load(open(runs / "smoke_segonly_uni1" / "eval_t2" / "test_summary.json"))
    assert sg["fusion"] == "dense" and "detection" not in sg and 0.0 <= sg["segmentation"]["dice_ivd_mean"] <= 1.0


def _ablation_names():
    import yaml
    return list(yaml.safe_load(open(ROOT / "configs/ablations_spineuni.yaml")))


def test_ablation_file_has_the_fourteen_variants():
    names = _ablation_names()
    assert len(names) == 14 and "uni_segonly" in names and "uni_jointscratch" in names


@pytest.mark.parametrize("name", [n for n in _ablation_names() if n != "uni_segonly"])
def test_every_ablation_runs_through_pipeline_and_eval(workspace, name):
    """Each ablation runs the staged pipeline + evaluation end to end (tiny CPU config)."""
    runs = workspace / "runs_abl"
    run("tools/run_uni.py", "--ablation", name, "--extra_config", *DEBUG, "--set", *_sets(workspace, runs),
        "--set_stage", "uni1:train.epochs=1", "uni1:train.patience=5", "uni5:train.epochs=1")
    d = runs / f"{name}_uni6"
    assert (d / "DONE").exists() and (runs / f"{name}_uni5" / "DONE").exists()
    summ = json.load(open(d / "eval_t2" / "test_summary.json"))
    assert math.isfinite(summ["segmentation"]["dice_ivd_mean"])
    if name == "uni_jointscratch":
        assert not (runs / f"{name}_uni1").exists()
    if name == "uni_nocls":
        assert not (runs / f"{name}_uni3").exists() and "clinical_oracle" not in summ
    if name == "uni_noreport":
        assert not (runs / f"{name}_uni4").exists() and "report_oracle" not in summ
    if name == "uni_noquerymask":
        assert summ["fusion"] == "dense" and "query" not in summ["segmentation"]["by_variant"]


def test_link_candidates_groups_queries_by_component():
    from spinemtl.engine.uni_evaluator import link_candidates
    cc = np.zeros((2, 16, 16), dtype=np.int32)
    cc[0, 2:6, 2:6] = 1
    cc[1, 2:6, 2:6] = 1
    cc[0, 10:14, 10:14] = 2
    r1 = np.zeros((8, 8), bool); r1[1:3, 1:3] = True       # 1/2-res region over component 1
    r2 = np.zeros((8, 8), bool); r2[5:7, 5:7] = True       # over component 2
    r3 = np.zeros((8, 8), bool); r3[0, 7] = True            # over background -> dropped
    e = lambda v: torch.full((4,), float(v))
    bags = link_candidates([(0, e(1), r1), (1, e(2), r1), (0, e(3), r2), (0, e(4), r3)], cc)
    assert sorted(bags) == [1, 2] and len(bags[1]) == 2 and len(bags[2]) == 1


def test_baseline_names_run_through_model_config():
    cfg = load_config(str(ROOT / "configs/uni_s1_seg.yaml"), DEBUG, ["model.name=unetpp"])
    m = SpineUni(cfg)
    assert not m.use_former and m.encode(torch.randn(1, 10, 64, 64))["logits"].shape == (1, 2, 64, 64)


@pytest.mark.parametrize("name", ["base_unet", "base_attunet", "base_unetpp"])
def test_dense_baselines_run_with_same_recipe_and_eval(workspace, name):
    runs = workspace / "runs_base"
    run("tools/run_uni.py", "--ablation", name, "--extra_config", *DEBUG, "--set", *_sets(workspace, runs))
    summ = json.load(open(runs / f"{name}_uni1" / "eval_t2" / "test_summary.json"))
    assert "detection" not in summ and 0.0 <= summ["segmentation"]["dice_ivd_mean"] <= 1.0
