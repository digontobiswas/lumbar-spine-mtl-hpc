"""Evaluation of all four SpineUni task families (segmentation, detection, classification, report)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..config import Config, apply_override
from ..data import labels as L
from ..data.dataset import SeriesStore, build_input, load_split
from ..data.objects import extract_objects
from ..data.report import build_report, field_accuracy, parse_report, tokenize
from ..models.aggregator import GatedAttentionMIL
from ..models.spineuni import SpineUni
from ..models.spineuni.boxes import cxcywh_to_xyxy
from ..models.spineuni.heads import mil_pool
from ..models.spineuni.matcher import match_batch
from ..models.spineuni.text import TASK_DET, TASK_GRADE
from ..losses.uni import disc_pairs
from ..utils import get_device, setup_logger, write_json
from . import metrics as M
from . import uni_metrics as UM
from .evaluator import PATH_COLS_P, PATH_COLS_Y, aggregate_bag, clinical_summary, disc_row, seg_summary, segmentation_summary, tune_thresholds
from .trainer import autocast_ctx
from .calibration import calibration_table  # noqa: F401
from .corruptions import CORRUPTIONS
from .efficiency import efficiency_report
from ..data.dataset import n_input_channels
from ..losses.clinical import corn_decode
from .uni_cached import generate_reports, reference_fields

CLASS_NAMES = ("disc", "vertebra", "canal")


def load_uni(ckpt_path: str, sets: Sequence[str], device: torch.device):
    """(model, aggregator or None, cfg) from a SpineUni checkpoint; `sets` override config entries."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = ck["config"]
    for s in sets:
        apply_override(raw, s)
    cfg = Config(raw)
    model = SpineUni(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    agg = None
    if "aggregator" in ck:
        agg = GatedAttentionMIL(int(cfg.model.dim), 128, 0.2, int(cfg.data.n_levels))
        agg.load_state_dict(ck["aggregator"])
        agg.to(device).eval()
    return model, agg, cfg


def _input(img: np.ndarray, idxs: Sequence[int], cfg, device) -> torch.Tensor:
    return torch.from_numpy(np.stack([build_input(img, s, cfg.data.channels, int(cfg.data.context)) for s in idxs])).to(device)


def _query_map(layer: dict, size: Tuple[int, int]) -> torch.Tensor:
    """(B,H,W) max over disc queries (class argmax = disc, p > 0.5) of the upsampled sigmoid query mask."""
    prob = layer["logits"].float().softmax(-1)
    sel = (prob[..., :3].argmax(-1) == 0) & (prob[..., 0] > 0.5)
    m = torch.nn.functional.interpolate(layer["masks"].float(), size=size, mode="bilinear", align_corners=False).sigmoid()
    return (m * sel[..., None, None]).amax(1)


@torch.no_grad()
def predict_series(model: SpineUni, img: np.ndarray, msk: np.ndarray, grad: dict, pid: int, cfg, device, amp_ctx
                   ) -> Dict[str, object]:
    """Dense probabilities / labels, query map, detections, and oracle + candidate disc-query embeddings."""
    n, bs, tta = img.shape[0], int(cfg.eval.batch_size), bool(cfg.eval.tta)
    h, w = img.shape[2:]
    out: Dict[str, object] = {"disc_prob": np.zeros((n, h, w), np.float32), "lab": np.zeros((n, h, w), np.uint8),
                              "qmap": None, "dets": [], "gts": [], "oracle": {}, "cands": []}
    use_q = model.use_former
    if use_q and model.query_mask:
        out["qmap"] = np.zeros((n, h, w), np.float32)
    for i in range(0, n, bs):
        idxs = list(range(i, min(i + bs, n)))
        x = _input(img, idxs, cfg, device)
        probs, qmaps = [], []
        for flipped in ([False, True] if tta else [False]):
            with amp_ctx:
                bb = model.encode(x.flip(-1) if flipped else x)
                p = bb["logits"].float().softmax(1)
                probs.append(p.flip(-1) if flipped else p)
                if not use_q:
                    continue
                qd = model.query_forward(bb, TASK_DET)
                last = qd["layers"][-1]
                if out["qmap"] is not None:
                    qm = _query_map(last, (h, w))
                    qmaps.append(qm.flip(-1) if flipped else qm)
                if flipped:
                    continue
                qprob = last["logits"].float().softmax(-1)
                boxes = cxcywh_to_xyxy(last["boxes"].float())
                qg = model.query_forward(bb, TASK_GRADE)
            gt_objs = [extract_objects(np.asarray(msk[s]).astype(np.int64), grad, pid, int(cfg.data.n_levels),
                                       int(cfg.data.max_objects)) for s in idxs]
            gb = {k: torch.from_numpy(np.stack([o[k] for o in gt_objs])).to(device) for k in gt_objs[0]}
            matches = match_batch(qg["layers"][-1], gb)
            bi, qi, ti = disc_pairs(matches, gb)
            emb = qg["embed"].float().cpu()
            for b, j, t in zip(bi.tolist(), qi.tolist(), ti.tolist()):
                out["oracle"].setdefault(int(gb["obj_k"][b, t]), []).append(emb[b, j])
            gprob = qg["layers"][-1]["logits"].float().softmax(-1)
            gsel = (gprob[..., :3].argmax(-1) == 0) & (gprob[..., 0] > 0.5)
            for b in range(len(idxs)):
                cls = qprob[b, :, :3].argmax(-1)
                out["dets"].append((cls.cpu().numpy(), qprob[b].gather(1, cls[:, None])[:, 0].cpu().numpy(), boxes[b].cpu().numpy()))
                valid = gb["obj_valid"][b]
                out["gts"].append((gb["obj_cls"][b][valid].cpu().numpy(), gb["obj_k"][b][valid].cpu().numpy(),
                                   cxcywh_to_xyxy(gb["obj_box"][b][valid]).cpu().numpy()))
                lg = qg["layers"][-1]
                for j in gsel[b].nonzero()[:, 0].tolist():
                    if lg["masks"] is not None:
                        region = (lg["masks"][b, j].float().sigmoid() > 0.5).cpu().numpy()
                    else:   # no query-mask head: use the box rectangle at 1/2 resolution
                        x0, y0, x1, y1 = (cxcywh_to_xyxy(lg["boxes"][b, j].float()).clamp(0, 1).cpu().numpy() * np.array([w, h, w, h]) / 2).round().astype(int)
                        region = np.zeros((h // 2, w // 2), bool)
                        region[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True
                    out["cands"].append((idxs[b], emb[b, j], region))
        p = torch.stack(probs).mean(0)
        out["disc_prob"][idxs] = p[:, model.disc_idx].cpu().numpy()
        out["lab"][idxs] = p.argmax(1).cpu().numpy().astype(np.uint8)
        if qmaps:
            out["qmap"][idxs] = torch.stack(qmaps).mean(0).cpu().numpy()
    return out


def make_variants(pred: Dict[str, object], disc_idx: int) -> Dict[str, np.ndarray]:
    """Binary disc volumes: dense (argmax), query-only, and fused (max / avg of the two probability maps)."""
    dense = pred["lab"] == disc_idx
    v = {"dense": dense}
    if pred["qmap"] is not None:
        dp, qm = pred["disc_prob"], pred["qmap"]
        v.update({"query": qm > 0.5, "max": np.maximum(dp, qm) > 0.5, "avg": 0.5 * (dp + qm) > 0.5})
    return v


def link_candidates(cands, cc: np.ndarray) -> Dict[int, List[torch.Tensor]]:
    """Group candidate disc-query embeddings by the 3D predicted component their region overlaps most."""
    bags: Dict[int, List[torch.Tensor]] = {}
    for s, emb, region in cands:
        vals = cc[s][::2, ::2][region[: cc.shape[1] // 2, : cc.shape[2] // 2]]
        vals = vals[vals > 0]
        if vals.size:
            bags.setdefault(int(np.bincount(vals).argmax()), []).append(emb)
    return bags


def evaluate_series(model, cfg, store: SeriesStore, pid: int, grad: dict, device, amp_ctx) -> Dict[str, object]:
    """Everything needed from one series, for every mask variant (aggregation/report happen after fusion choice)."""
    img, msk, meta = store.get(pid)
    img, msk = np.asarray(img), np.asarray(msk).astype(np.int64)
    if cfg.eval.sequence == "t1":    # sequence transfer: feed T1 through the T2 input channels (T1 channels zeroed)
        img = img.copy()
        img[:, 0], img[:, 1] = img[:, 1], 0
    gt_inst = np.where(msk >= 200, msk - 200, 0)
    pred = predict_series(model, img, msk, grad, pid, cfg, device, amp_ctx)
    res: Dict[str, object] = {"pid": pid, "variants": {}, "gt_inst": gt_inst, "pred": pred}
    for name, vol in make_variants(pred, model.disc_idx).items():
        seg, cc, per_disc = segmentation_summary(vol, gt_inst, meta["spacing_mm"])
        seg.update({"series_id": f"{pid}_t2", "patient_id": pid, "manufacturer": meta.get("manufacturer", ""),
                    "field_strength": meta.get("field_strength", float("nan"))})
        e2e: Dict[int, Tuple[int, torch.Tensor]] = {}
        for comp, embs in link_candidates(pred["cands"], cc).items():
            k, ov = M.best_overlap(gt_inst, cc == comp)
            if k and (k not in e2e or ov > e2e[k][0]):
                e2e[k] = (ov, torch.stack(embs))
        res["variants"][name] = {"seg": seg, "per_disc": per_disc, "e2e": e2e,
                                 "n_missed": len([k for k in np.unique(gt_inst) if k > 0 and k not in e2e])}
    if cfg.data.seg_target == "anatomy":
        for cls, nm in ((1, "vertebra"), (3, "canal")):
            res[f"dice_{nm}"] = M.dice(pred["lab"] == cls, (msk >= 1) & (msk <= 99) if cls == 1 else msk == 100)
    res["ref_fields"] = reference_fields(store, grad, pid)
    return res


def detection_of(results: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """COCO-style AP (per class) over all slices of the given series + 3D disc detection rate."""
    dets: Dict[int, list] = {c: [] for c in range(3)}
    gts: Dict[int, dict] = {c: {} for c in range(3)}
    img_id, found, total = 0, 0, 0
    for r in results:
        if not r["pred"]["dets"]:
            continue
        hit: Dict[int, bool] = {}
        for (cls, score, boxes), (gcls, gk, gbox) in zip(r["pred"]["dets"], r["pred"]["gts"]):
            for c in range(3):
                dets[c] += [(img_id, float(score[j]), boxes[j]) for j in np.nonzero(cls == c)[0]]
                gts[c][img_id] = gbox[gcls == c]
            for k, gb in zip(gk[gcls == 0], gbox[gcls == 0]):
                d = [boxes[j] for j in np.nonzero((cls == 0) & (score > 0.5))[0]]
                hit[int(k)] = hit.get(int(k), False) or (bool(d) and bool(UM.iou_matrix(gb[None], np.stack(d)).max() >= 0.5))
            img_id += 1
        found, total = found + sum(hit.values()), total + len(hit)
    out = UM.detection_metrics(dets, gts, CLASS_NAMES)
    out["disc_detection_rate_3d"] = found / total if total else float("nan")
    return out


@torch.no_grad()
def grade_probs(agg: GatedAttentionMIL, bag: torch.Tensor, device) -> Dict[str, float]:
    """P(Pfirrmann = g), g = 1..5, from the CORN cumulative probabilities (for calibration tables)."""
    p = torch.cumprod(torch.sigmoid(agg(bag[None].to(device))["corn"].float()), 1)[0].cpu().numpy()   # P(y > j), j=1..4
    cum = np.concatenate([[1.0], p, [0.0]])
    return {f"pg_{g}": float(cum[g - 1] - cum[g]) for g in range(1, 6)}


def finalize(model, agg, cfg, results: List[Dict[str, object]], variant: str, grad: dict, device
             ) -> Dict[str, object]:
    """Disc-level classification rows (oracle / e2e, MIL) and generated reports for the chosen variant."""
    n_lv = int(cfg.data.n_levels)
    rows = {"oracle": [], "e2e": []}
    reports = []
    n_missed = 0
    pooled = lambda bag: mil_pool(agg, bag[None].to(device)).float().cpu()[0] if agg is not None else bag.float().mean(0)
    for r in results:
        pid = r["pid"]
        oracle = {k: torch.stack(v) for k, v in r["pred"]["oracle"].items()}
        e2e = {k: b for k, (_, b) in r["variants"][variant]["e2e"].items()}
        n_missed += r["variants"][variant]["n_missed"]
        emb_o, emb_e, k_e = [], [], []
        for src, name in ((oracle, "oracle"), (e2e, "e2e")):
            for k, bag in src.items():
                pr = aggregate_bag(agg, bag, device) if agg is not None else None
                if pr is not None:
                    row = disc_row(pid, k, pr, grad, n_lv, len(bag))
                    row.update(grade_probs(agg, bag, device))
                    rows[name].append(row)
                if name == "e2e":
                    emb_e.append(pooled(bag)), k_e.append(pr["level"] + 1 if pr is not None else k)
        if model.report is not None:
            ref = r["ref_fields"]
            ks_o = sorted(oracle)
            items = [{"emb": torch.stack([pooled(oracle[k]) for k in ks_o]) if ks_o else torch.zeros(0, model.dim),
                      "k": torch.tensor(ks_o, dtype=torch.long)},
                     {"emb": torch.stack(emb_e) if emb_e else torch.zeros(0, model.dim),
                      "k": torch.tensor(k_e, dtype=torch.long)}]
            texts = generate_reports(model, items, device)
            reports.append({"pid": pid, "reference": build_report(ref), "oracle": texts[0], "e2e": texts[1], "ref_fields": ref})
    return {"rows": rows, "reports": reports, "n_missed": n_missed}


def report_summary(reports: List[dict], key: str) -> Dict[str, float]:
    """Field accuracy, exact match, BLEU-4 and ROUGE-L of generated vs. reference reports."""
    if not reports:
        return {}
    out = field_accuracy([r["ref_fields"] for r in reports], [parse_report(r[key]) for r in reports])
    refs, hyps = [tokenize(r["reference"]) for r in reports], [tokenize(r[key]) for r in reports]
    out["bleu4"], out["rouge_l"] = UM.bleu4(refs, hyps), UM.rouge_l(refs, hyps)
    return out


def run_split(model, cfg, patients, grad, device, amp_ctx, log, tag) -> List[Dict[str, object]]:
    store = SeriesStore(cfg.data.root)
    if cfg.eval.sequence == "t1":
        patients = [p for p in patients if store.get(p)[2].get("has_t1", False)]
    res = []
    for i, pid in enumerate(patients):
        r = evaluate_series(model, cfg, store, pid, grad, device, amp_ctx)
        res.append(r)
        log.info(f"[{tag}] {i + 1}/{len(patients)} {pid}_t2 dice(dense)={r['variants']['dense']['seg']['dice_ivd']:.4f}")
    return res


def robustness_eval(model, cfg, patients: Sequence[int], grad: dict, device, amp_ctx, variant: str) -> Dict[str, dict]:
    """Mean disc Dice of the chosen mask variant under synthetic corruptions of the test images."""
    store = SeriesStore(cfg.data.root)
    out: Dict[str, dict] = {}
    for name in ["clean", *CORRUPTIONS]:
        dices = []
        for pid in patients:
            img, msk, _ = store.get(pid)
            img, msk = np.asarray(img), np.asarray(msk).astype(np.int64)
            if name != "clean":
                img = CORRUPTIONS[name](img)
            vol = make_variants(predict_series(model, img, msk, grad, pid, cfg, device, amp_ctx), model.disc_idx)[variant]
            dices.append(M.dice(vol, msk >= 200) if vol.any() else 0.0)
        out[name] = {"dice_mean": float(np.mean(dices)), "dice_std": float(np.std(dices)), "n": len(dices)}
    return out


def choose_fusion(val: List[Dict[str, object]]) -> Tuple[str, Dict[str, float]]:
    """Best of dense/max/avg by mean validation Dice (ties -> dense); also returns all variants' val Dice."""
    names = list(val[0]["variants"])
    means = {n: float(np.mean([r["variants"][n]["seg"]["dice_ivd"] for r in val])) for n in names}
    cand = [n for n in ("dense", "max", "avg") if n in means]
    return max(cand, key=lambda n: (means[n], n == "dense")), means


def evaluate_uni(ckpt: str, split: Optional[str] = None, sets: Sequence[str] = (), robustness: bool = False,
                 efficiency: bool = True) -> Dict[str, object]:
    """Evaluate a SpineUni checkpoint on val + test; writes runs/<exp>/eval_t2/ (see SPEC_SPINEUNI section 7)."""
    sets = list(sets) + ([f"data.split={split}"] if split else [])
    device = get_device("auto")
    model, agg, cfg = load_uni(ckpt, sets, device)
    out = Path(ckpt).resolve().parent / f"eval_{cfg.eval.tag or cfg.eval.sequence}"
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    amp_ctx, _ = autocast_ctx(device, bool(cfg.train.amp))
    grad = L.load_gradings(Path(cfg.data.root) / "radiological_gradings.csv")
    log.info(f"evaluating {ckpt} split={cfg.data.split} former={model.use_former} tta={cfg.eval.tta}")
    val = run_split(model, cfg, load_split(cfg, "val"), grad, device, amp_ctx, log, "val")
    test = run_split(model, cfg, load_split(cfg, "test"), grad, device, amp_ctx, log, "test")
    fusion, val_means = choose_fusion(val)
    log.info(f"fusion chosen on validation: {fusion} (val Dice {val_means})")
    fin = {"val": finalize(model, agg, cfg, val, fusion, grad, device) if model.use_former else None,
           "test": finalize(model, agg, cfg, test, fusion, grad, device) if model.use_former else None}
    thr = tune_thresholds(fin["val"]["rows"]["oracle"]) if fin["val"] else np.full(7, 0.5)
    summaries = {}
    for name, res, boot in (("val", val, False), ("test", test, True)):
        seg = {v: seg_summary(pd.DataFrame([r["variants"][v]["seg"] for r in res]), boot) for v in res[0]["variants"]}
        summ = {"split": cfg.data.split, "checkpoint": str(ckpt), "fusion": fusion, "val_dice_by_variant": val_means,
                "segmentation": dict(seg[fusion], by_variant=seg), "thresholds": thr.tolist()}
        if cfg.data.seg_target == "anatomy":
            summ["segmentation"]["dice_vertebra_dense"] = float(np.mean([r["dice_vertebra"] for r in res]))
            summ["segmentation"]["dice_canal_dense"] = float(np.mean([r["dice_canal"] for r in res]))
        if model.use_former:
            summ["detection"] = detection_of(res)
            f = fin[name]
            if agg is not None:
                summ["clinical_oracle"] = clinical_summary(f["rows"]["oracle"], thr)
                summ["clinical_e2e"] = dict(clinical_summary(f["rows"]["e2e"], thr), n_missed_discs=f["n_missed"])
            if f["reports"]:
                summ["report_oracle"], summ["report_e2e"] = report_summary(f["reports"], "oracle"), report_summary(f["reports"], "e2e")
        write_json(summ, out / f"{name}_summary.json")
        summaries[name] = summ
    cols = ["series_id", "patient_id", "manufacturer", "field_strength", "dice_ivd", "hd95_ivd", "assd_ivd",
            "ivd_instance_dice", "ivd_detected"]
    df = pd.DataFrame([r["variants"][fusion]["seg"] for r in test])[cols]
    if model.use_former:
        df["ap50_disc"] = [detection_of([r])["ap50_disc"] for r in test]
    for v in test[0]["variants"]:
        df[f"dice_{v}"] = [r["variants"][v]["seg"]["dice_ivd"] for r in test]
    df.to_csv(out / "test_segmentation_per_series.csv", index=False)
    pd.DataFrame([{"series_id": f"{r['pid']}_t2", "patient_id": r["pid"], "disc": k, "dice": d, "pfirrmann":
                   (grad[(r["pid"], k)]["pfirr"] if (r["pid"], k) in grad else -1), "voxels": v}
                  for r in test for k, (d, v) in r["variants"][fusion]["per_disc"].items()],
                 columns=["series_id", "patient_id", "disc", "dice", "pfirrmann", "voxels"]).to_csv(out / "test_segmentation_per_disc.csv", index=False)
    for key in ("oracle", "e2e"):
        pd.DataFrame(fin["test"]["rows"][key] if fin["test"] else []).to_csv(out / f"test_discs_{key}.csv", index=False)
    if fin["test"] and fin["test"]["reports"]:
        write_json(fin["test"]["reports"], out / "test_reports.json")
    pd.DataFrame(fin["val"]["rows"]["oracle"] if fin["val"] else []).to_csv(out / "val_discs_oracle.csv", index=False)
    if efficiency:
        eff = efficiency_report(model, n_input_channels(cfg.data), int(cfg.eval.efficiency_size), int(cfg.eval.efficiency_runs),
                                device, int(np.mean([r["pred"]["lab"].shape[0] for r in test])), agg)
        write_json(eff, out / "efficiency.json")
        log.info(f"efficiency: {eff['params']['total'] / 1e6:.2f} M params, {eff['gmacs']:.1f} GMACs, "
                 f"{eff['latency_ms_per_slice']:.1f} ms/slice")
    if robustness:
        write_json(robustness_eval(model, cfg, [r["pid"] for r in test], grad, device, amp_ctx, fusion), out / "robustness.json")
    s = summaries["test"]["segmentation"]
    log.info("=== TEST SUMMARY ===")
    log.info(f"fusion={fusion} Dice {s['dice_ivd_mean']:.4f} HD95 {s['hd95_ivd_mean']:.2f} mm")
    for key in ("detection", "clinical_oracle", "clinical_e2e", "report_oracle", "report_e2e"):
        if key in summaries["test"]:
            log.info(f"{key}: " + ", ".join(f"{k}={v:.4f}" for k, v in summaries["test"][key].items()
                                            if isinstance(v, float) and k in ("map50", "ap50_disc", "mean_auroc", "pfirrmann_qwk", "level_acc", "field_acc_macro", "bleu4")))
    log.info(f"results in {out}")
    return summaries["test"]
