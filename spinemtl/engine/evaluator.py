"""3D evaluation: segmentation metrics, oracle / end-to-end clinical metrics, bootstrap CI, result files."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..config import Config, apply_override
from ..data import labels as L
from ..data.dataset import SeriesStore, build_input, load_split
from ..losses.clinical import corn_decode
from ..models.aggregator import GatedAttentionMIL
from ..models.multitask import SpineMTNet
from ..models.regions import GTRegions
from ..utils import get_device, setup_logger, write_json
from . import metrics as M
from .trainer import autocast_ctx, pooling_mode

PATH_COLS_P = [f"p_{n}" for n in L.PATH_NAMES]
PATH_COLS_Y = [f"y_{n}" for n in L.PATH_NAMES]


# ----------------------------------------------------------------------------- loading
def load_for_eval(ckpt_path: str, sets: Sequence[str], device: torch.device):
    """(model, aggregator or None, cfg) from a checkpoint; `sets` override config entries (e.g. data.root)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ck["config"]
    for s in sets:
        apply_override(raw, s)
    cfg = Config(raw)
    model = SpineMTNet(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    agg = None
    if "aggregator" in ck:
        agg = GatedAttentionMIL(int(cfg.model.disc.dim), int(cfg.aggregate.hidden), float(cfg.aggregate.dropout),
                                int(cfg.data.n_levels))
        agg.load_state_dict(ck["aggregator"])
        agg.to(device).eval()
    return model, agg, cfg


# ----------------------------------------------------------------------------- per-series inference
def _batch_input(img: np.ndarray, idxs: Sequence[int], cfg, device) -> torch.Tensor:
    x = np.stack([build_input(img, s, cfg.data.channels, int(cfg.data.context)) for s in idxs])
    return torch.from_numpy(x).to(device)


@torch.no_grad()
def predict_volume(model: SpineMTNet, img: np.ndarray, cfg, device, amp_ctx, bs: int = 4) -> np.ndarray:
    """Disc mask (n_sag,H,W) bool from the final (refined unless disabled) logits."""
    n = img.shape[0]
    out = np.zeros(img.shape[0:1] + img.shape[2:], dtype=bool)
    for i in range(0, n, bs):
        idxs = list(range(i, min(i + bs, n)))
        with amp_ctx:
            final = model(_batch_input(img, idxs, cfg, device), mode="infer")["final"]
        out[idxs] = (final.float().argmax(1) == model.disc_idx).cpu().numpy()
    return out


@torch.no_grad()
def volume_bags(model: SpineMTNet, img: np.ndarray, inst_vol: np.ndarray, cfg, device, amp_ctx, bs: int = 4
                ) -> Dict[int, torch.Tensor]:
    """Per-disc token bags {disc id: (S, dim)} using the regions given by `inst_vol` (GT instances for the
    oracle, linked 3D predicted components for end-to-end), slice by slice."""
    bags: Dict[int, List[torch.Tensor]] = {}
    max_d = int(cfg.data.max_discs)
    n = img.shape[0]
    for i in range(0, n, bs):
        idxs = list(range(i, min(i + bs, n)))
        inst = inst_vol[idxs].astype(np.int64)
        ids = np.zeros((len(idxs), max_d), dtype=np.int64)
        for b in range(len(idxs)):
            found = L.disc_ids_from_inst(inst[b], max_d)
            ids[b, :len(found)] = found
        ids_t = torch.from_numpy(ids).to(device)
        regions = GTRegions(torch.from_numpy(inst).to(device), ids_t, ids_t > 0)
        with amp_ctx:
            tok = model.extract_tokens(_batch_input(img, idxs, cfg, device), regions, pooling_mode(cfg))["tokens"]
        tok = tok.float().cpu()
        for b in range(len(idxs)):
            for d in range(max_d):
                if ids[b, d] > 0:
                    bags.setdefault(int(ids[b, d]), []).append(tok[b, d])
    return {k: torch.stack(v) for k, v in bags.items()}


@torch.no_grad()
def aggregate_bag(agg: GatedAttentionMIL, bag: torch.Tensor, device) -> Dict[str, object]:
    """MIL prediction for one bag: pathology probabilities, Pfirrmann grade / expectation, level."""
    out = agg(bag[None].to(device))
    grade, expected = corn_decode(out["corn"])
    return {"path": torch.sigmoid(out["path"].float())[0].cpu().numpy(), "grade": int(grade[0]),
            "expected": float(expected[0]), "level": int(out["level"][0].argmax())}


def disc_row(pid: int, k: int, pred: Dict[str, object], grad: dict, n_levels: int, n_slices: int) -> dict:
    """One result row (predictions + labels, -1 = unknown label)."""
    g = grad.get((pid, k))
    row = {"series_id": f"{pid}_t2", "patient_id": pid, "disc": k, "n_slices": n_slices}
    for j, name in enumerate(L.PATH_NAMES):
        row[f"p_{name}"] = float(pred["path"][j])
        row[f"y_{name}"] = float(g["path"][j]) if g is not None else -1.0
    row.update({"pfirr_pred": pred["grade"], "pfirr_expected": pred["expected"],
                "pfirr_true": int(g["pfirr"]) if g is not None else -1,
                "level_pred": pred["level"], "level_true": L.level_label(k, n_levels)})
    return row


# ----------------------------------------------------------------------------- one series
def segmentation_summary(pred: np.ndarray, gt_inst: np.ndarray, spacing: Sequence[float]):
    """(series metrics dict, predicted component map, per-GT-disc Dice dict)."""
    gt = gt_inst > 0
    cc, _ = M.components_3d(pred)
    hd95, assd = M.hd95_assd(pred, gt, spacing)
    inst_dice, detection, _ = M.instance_metrics(cc, gt_inst)
    res = {"dice_ivd": M.dice(pred, gt) if pred.any() else 0.0, "hd95_ivd": hd95, "assd_ivd": assd,
           "ivd_instance_dice": inst_dice, "ivd_detected": detection}
    return res, cc, M.per_disc_dice(pred, gt_inst)


def evaluate_series(model, agg, cfg, store: SeriesStore, pid: int, grad: dict, device, amp_ctx) -> Dict[str, object]:
    """All results of one patient's T2 series."""
    img, msk, meta = store.get(pid)
    img = np.asarray(img)
    msk = np.asarray(msk).astype(np.int64)
    gt_inst = np.where(msk >= 200, msk - 200, 0)
    pred = predict_volume(model, img, cfg, device, amp_ctx)
    seg, cc, disc_dice = segmentation_summary(pred, gt_inst, meta["spacing_mm"])
    seg.update({"series_id": f"{pid}_t2", "patient_id": pid, "manufacturer": meta.get("manufacturer", ""),
                "field_strength": meta.get("field_strength", float("nan"))})
    per_disc = [{"series_id": f"{pid}_t2", "patient_id": pid, "disc": k, "dice": d,
                 "pfirrmann": (grad[(pid, k)]["pfirr"] if (pid, k) in grad else -1), "voxels": v}
                for k, (d, v) in disc_dice.items()]
    out = {"seg": seg, "per_disc": per_disc, "oracle": [], "e2e": [], "n_missed": 0}
    if agg is None or model.disc_former is None:
        return out
    n_lv = int(cfg.data.n_levels)
    for k, bag in volume_bags(model, img, gt_inst, cfg, device, amp_ctx).items():
        out["oracle"].append(disc_row(pid, k, aggregate_bag(agg, bag, device), grad, n_lv, len(bag)))
    # end-to-end: every predicted 3D component is one disc; matched to a GT disc by maximal overlap.
    best: Dict[int, Tuple[int, dict]] = {}
    for comp, bag in volume_bags(model, img, cc, cfg, device, amp_ctx).items():
        k, overlap = M.best_overlap(gt_inst, cc == comp)
        if k == 0:
            continue
        if k not in best or overlap > best[k][0]:   # one component per GT disc: keep the largest overlap
            row = disc_row(pid, k, aggregate_bag(agg, bag, device), grad, n_lv, len(bag))
            row["comp_id"] = comp
            best[k] = (overlap, row)
    out["e2e"] = [r for _, r in best.values()]
    out["n_missed"] = len([k for k in np.unique(gt_inst) if k > 0 and k not in best])
    return out


# ----------------------------------------------------------------------------- summaries
def clinical_summary(rows: List[dict], thresholds: np.ndarray) -> Dict[str, float]:
    """Clinical metrics from result rows using per-pathology thresholds for F1."""
    if not rows:
        return {"n_discs": 0}   # e.g. nothing predicted / matched in the end-to-end setting
    df = pd.DataFrame(rows)
    res = M.clinical_metrics(df[PATH_COLS_P].values, df[PATH_COLS_Y].values, df["pfirr_pred"].values,
                             df["pfirr_true"].values, df["level_pred"].values, df["level_true"].values, thresholds)
    res["n_discs"] = int(len(df))
    return res


def tune_thresholds(rows: List[dict]) -> np.ndarray:
    """Youden-J threshold per pathology from (val, oracle) rows; 0.5 where undefined."""
    thr = np.full(7, 0.5)
    if not rows:
        return thr
    df = pd.DataFrame(rows)
    for j in range(7):
        ok = df[PATH_COLS_Y[j]].values >= 0
        if ok.any():
            thr[j] = M.youden_threshold(df[PATH_COLS_Y[j]].values[ok].astype(int), df[PATH_COLS_P[j]].values[ok])
    return thr


def seg_summary(df: pd.DataFrame, bootstrap: bool) -> Dict[str, float]:
    """Mean segmentation metrics over series (+ bootstrap CI of the mean Dice on request)."""
    out = {"n_series": int(len(df)), "dice_ivd_mean": float(df["dice_ivd"].mean()), "dice_ivd_std": float(df["dice_ivd"].std(ddof=0)),
           "hd95_ivd_mean": M.nanmean(df["hd95_ivd"]), "assd_ivd_mean": M.nanmean(df["assd_ivd"]),
           "ivd_instance_dice_mean": M.nanmean(df["ivd_instance_dice"]), "detection_rate_mean": M.nanmean(df["ivd_detected"])}
    if bootstrap:
        lo, hi = M.bootstrap_ci(df["dice_ivd"].values, 2000, 0)  # patient level (one T2 series per patient)
        out["dice_ivd_ci95"] = [lo, hi]
    return out


def run_split(model, agg, cfg, patients: Sequence[int], grad, device, amp_ctx, log, tag: str) -> Dict[str, object]:
    """Evaluate all patients of a split and gather the tables."""
    store = SeriesStore(cfg.data.root)
    res = {"seg": [], "per_disc": [], "oracle": [], "e2e": [], "n_missed": 0}
    for i, pid in enumerate(patients):
        r = evaluate_series(model, agg, cfg, store, pid, grad, device, amp_ctx)
        res["seg"].append(r["seg"])
        for key in ("per_disc", "oracle", "e2e"):
            res[key] += r[key]
        res["n_missed"] += r["n_missed"]
        log.info(f"[{tag}] {i + 1}/{len(patients)} {pid}_t2 dice={r['seg']['dice_ivd']:.4f} hd95={r['seg']['hd95_ivd']:.2f}")
    return res


def evaluate(ckpt: str, split: Optional[str] = None, no_refine: bool = False, sets: Sequence[str] = ()) -> Dict[str, object]:
    """Evaluate a checkpoint on the val and test series of `split`; writes runs/<exp>/eval_t2[_coarse]/."""
    sets = list(sets) + ([f"data.split={split}"] if split else [])
    device = get_device("auto")
    model, agg, cfg = load_for_eval(ckpt, sets, device)
    if no_refine:
        model.dtf_enabled = False
    out = Path(ckpt).resolve().parent / ("eval_t2_coarse" if no_refine else "eval_t2")
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    amp_ctx, _ = autocast_ctx(device, bool(cfg.train.amp))
    grad = L.load_gradings(Path(cfg.data.root) / "radiological_gradings.csv")
    log.info(f"evaluating {ckpt} split={cfg.data.split} refine={model.dtf is not None and not no_refine} "
             f"aggregator={'yes' if agg is not None else 'no'}")
    val = run_split(model, agg, cfg, load_split(cfg, "val"), grad, device, amp_ctx, log, "val")
    test = run_split(model, agg, cfg, load_split(cfg, "test"), grad, device, amp_ctx, log, "test")
    thr = tune_thresholds(val["oracle"])
    summaries = {}
    for name, res, boot in (("val", val, False), ("test", test, True)):
        df = pd.DataFrame(res["seg"])
        summ = {"split": cfg.data.split, "checkpoint": str(ckpt), "refine": bool(model.dtf is not None and not no_refine),
                "segmentation": seg_summary(df, boot), "thresholds": thr.tolist()}
        if agg is not None:
            summ["clinical_oracle"] = clinical_summary(res["oracle"], thr)
            summ["clinical_e2e"] = dict(clinical_summary(res["e2e"], thr), n_missed_discs=res["n_missed"])
        write_json(summ, out / f"{name}_summary.json")
        summaries[name] = summ
    cols = ["series_id", "patient_id", "manufacturer", "field_strength", "dice_ivd", "hd95_ivd", "assd_ivd",
            "ivd_instance_dice", "ivd_detected"]
    pd.DataFrame(test["seg"])[cols].to_csv(out / "test_segmentation_per_series.csv", index=False)
    pd.DataFrame(test["per_disc"], columns=["series_id", "patient_id", "disc", "dice", "pfirrmann", "voxels"]).to_csv(
        out / "test_segmentation_per_disc.csv", index=False)
    pd.DataFrame(test["oracle"]).to_csv(out / "test_discs_oracle.csv", index=False)
    pd.DataFrame(test["e2e"]).to_csv(out / "test_discs_e2e.csv", index=False)
    t = summaries["test"]
    s = t["segmentation"]
    log.info("=== TEST SUMMARY ===")
    log.info(f"Dice {s['dice_ivd_mean']:.4f} (95% CI {s.get('dice_ivd_ci95')}) HD95 {s['hd95_ivd_mean']:.2f} mm "
             f"ASSD {s['assd_ivd_mean']:.2f} mm instance-Dice {s['ivd_instance_dice_mean']:.4f} detection {s['detection_rate_mean']:.3f}")
    for key in ("clinical_oracle", "clinical_e2e"):
        if key in t and t[key].get("n_discs"):
            c = t[key]
            log.info(f"{key}: mean AUROC {c['mean_auroc']:.4f} QWK {c['pfirrmann_qwk']:.4f} level acc {c['level_acc']:.4f} "
                     f"(n={c['n_discs']})")
    log.info(f"results in {out}")
    return t
