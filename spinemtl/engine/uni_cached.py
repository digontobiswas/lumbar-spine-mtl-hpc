"""SpineUni S4 (report decoder on mean-pooled disc embeddings) and S6 (MIL aggregator + report fine-tuning)."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from spinemtl.utils import atomic_save
from torch.utils.data import DataLoader

from ..config import Config
from ..data import labels as L
from ..data.dataset import SeriesStore, load_split
from ..data.report import PAD_ID, build_report, decode, encode, field_accuracy, fields_from_labels, parse_report
from ..data.uni_dataset import UniSliceDataset
from ..losses.uni import disc_pairs, report_loss
from ..losses.weighting import TaskWeighting
from ..models.aggregator import GatedAttentionMIL
from ..models.spineuni import SpineUni
from ..models.spineuni.heads import mil_pool
from ..models.spineuni.matcher import match_batch
from ..models.spineuni.text import TASK_GRADE
from ..utils import get_device, seed_everything, setup_logger, to_device, write_json
from .aggregate import collate_bags, eval_bags, mil_losses
from .repro import write_env_json
from .schedule import EarlyStopper, lr_factor
from .trainer import autocast_ctx, load_init, pos_weight_for

Bag = Dict[str, object]


# ----------------------------------------------------------------------------- bag extraction
@torch.no_grad()
def extract_bags(model: SpineUni, cfg, split: str, passes: int, device, amp_ctx, log) -> List[Bag]:
    """Per (pass, patient, disc k) bags of the disc-query embeddings (grade prompt) of all slices where a query
    is Hungarian-matched to that GT disc. Pass 0 is clean, further passes use the training augmentation."""
    bags: Dict[tuple, Bag] = {}
    model.eval()
    for p in range(passes):
        ds = UniSliceDataset(cfg, split, train=(p > 0), empty_ratio=0.0)
        for batch in DataLoader(ds, int(cfg.data.batch_size), shuffle=False, num_workers=int(cfg.data.num_workers)):
            batch = to_device(batch, device)
            with amp_ctx:
                q = model.query_forward(model.encode(batch["x"]), TASK_GRADE)
            bi, qi, ti = disc_pairs(match_batch(q["layers"][-1], batch), batch)
            emb = q["embed"].float().cpu()
            for b, j, t in zip(bi.tolist(), qi.tolist(), ti.tolist()):
                k, pid = int(batch["obj_k"][b, t]), int(batch["meta"]["patient"][b])
                bag = bags.setdefault((p, pid, k), {"tokens": [], "path": batch["obj_path"][b, t].cpu(),
                                                    "pfirr": int(batch["obj_pfirr"][b, t]),
                                                    "level": int(batch["obj_level"][b, t]),
                                                    "pass": p, "pid": pid, "k": k})
                bag["tokens"].append(emb[b, j])
    out = []
    for bag in bags.values():
        bag["tokens"] = torch.stack(bag["tokens"])
        out.append(bag)
    log.info(f"{split}: {len(out)} bags from {passes} pass(es)")
    return out


def reference_fields(store: SeriesStore, gradings: dict, pid: int) -> Dict[int, Dict[str, int]]:
    """Reference report fields of a series: discs present in its mask that have known gradings."""
    msk = np.asarray(store.get(pid)[1])
    ks = [int(v) - 200 for v in np.unique(msk[msk >= 200])]
    ks = [k for k in ks if (pid, k) in gradings]
    return fields_from_labels(ks, [gradings[(pid, k)]["path"] for k in ks], [gradings[(pid, k)]["pfirr"] for k in ks])


# ----------------------------------------------------------------------------- report items
def disc_embeddings(bags: Sequence[Bag], mode: str, agg: Optional[GatedAttentionMIL], device) -> List[Dict[str, object]]:
    """Group bags per (pass, patient) -> report items. `mode`: 'mean' (mean-pool) or 'mil' (MIL-pooled z)."""
    groups: Dict[tuple, List[Bag]] = defaultdict(list)
    for b in bags:
        groups[(b["pass"], b["pid"])].append(b)
    items = []
    for (p, pid), bs in groups.items():
        bs = sorted(bs, key=lambda b: b["k"])
        if mode == "mean":
            emb = torch.stack([b["tokens"].mean(0) for b in bs])
        else:
            with torch.no_grad():
                x, mask, _ = collate_bags(bs, 0.0, torch.Generator(), device)
                emb = mil_pool(agg, x, mask).cpu()
        ks = [b["k"] for b in bs]
        fields = fields_from_labels(ks, [b["path"] for b in bs], [b["pfirr"] for b in bs])
        items.append({"emb": emb, "k": torch.tensor(ks), "pid": pid, "pass": p, "fields": fields,
                      "tokens": encode(build_report(fields), 256)})
    return items


def pad_items(items: Sequence[Dict[str, object]], device):
    """(emb (B,M,D), k (B,M), mask (B,M)) padded from report items / (emb, k) pairs."""
    m = max(len(i["emb"]) for i in items)
    d = items[0]["emb"].shape[-1]
    emb, k = torch.zeros(len(items), m, d), torch.zeros(len(items), m, dtype=torch.long)
    mask = torch.zeros(len(items), m, dtype=torch.bool)
    for n, it in enumerate(items):
        e = len(it["emb"])
        emb[n, :e], k[n, :e], mask[n, :e] = it["emb"], it["k"], True
    return emb.to(device), k.to(device), mask.to(device)


@torch.no_grad()
def generate_reports(model: SpineUni, items: Sequence[Dict[str, object]], device, bs: int = 16) -> List[str]:
    """Greedy-decoded template reports for items with `emb` (M,D) and `k` (M,)."""
    model.eval()
    texts: List[str] = []
    for i in range(0, len(items), bs):
        emb, k, mask = pad_items(items[i:i + bs], device)
        mem, pad = model.report_memory(emb, k, mask)
        texts += [decode(ids) for ids in model.report.generate(mem, pad)]
    return texts


def report_val_acc(model, val_items, refs: Dict[int, dict], device) -> Dict[str, float]:
    """Field-level accuracy of generated vs. reference reports on the (clean) validation items."""
    if not val_items:
        return {"field_acc_macro": 0.0}
    hyps = [parse_report(t) for t in generate_reports(model, val_items, device)]
    return field_accuracy([refs[i["pid"]] for i in val_items], hyps)


def train_report(model: SpineUni, tr_items, va_items, refs, cfg, device, log, out: Path, tag: str) -> dict:
    """Train only the report decoder (teacher forcing); returns {state, best, history}."""
    rt = cfg.report_train
    params = list(model.report.parameters())
    opt = torch.optim.AdamW(params, lr=float(rt.lr), weight_decay=float(cfg.train.weight_decay))
    epochs, bs = int(rt.epochs), int(rt.batch)
    best, best_state, history = -1.0, {k: v.clone() for k, v in model.report.state_dict().items()}, []
    for epoch in range(epochs):
        model.report.train()
        g = torch.Generator().manual_seed(int(cfg.seed) + epoch)
        order = torch.randperm(len(tr_items), generator=g).tolist()
        tot, n = 0.0, 0
        for i in range(0, len(order), bs):
            chunk = [tr_items[j] for j in order[i:i + bs]]
            for gr in opt.param_groups:
                gr["lr"] = float(rt.lr) * lr_factor(epoch + i / max(len(order), 1), epochs, 0, 0.01)
            emb, k, mask = pad_items(chunk, device)
            tok = torch.nn.utils.rnn.pad_sequence([torch.tensor(c["tokens"]) for c in chunk], batch_first=True,
                                                  padding_value=PAD_ID).to(device)
            with torch.no_grad():
                mem, pad = model.report_memory(emb, k, mask)
            loss = report_loss(model.report(tok, mem, pad), tok)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot, n = tot + float(loss.detach()), n + 1
        acc = report_val_acc(model, va_items, refs, device)["field_acc_macro"]
        history.append({"epoch": epoch + 1, "report_loss": tot / max(n, 1), "report_acc": acc})
        if acc > best:
            best, best_state = acc, {k2: v.clone() for k2, v in model.report.state_dict().items()}
        log.info(f"[{tag}] report epoch {epoch + 1}/{epochs} loss={tot / max(n, 1):.4f} field_acc={acc:.4f}")
    pd.DataFrame(history).to_csv(out / f"history_{tag}.csv", index=False)
    model.report.load_state_dict(best_state)
    return {"best": best, "history": history}


# ----------------------------------------------------------------------------- MIL
def train_mil(cfg, tr_bags, va_bags, device, log, out: Path) -> tuple:
    """Gated-attention MIL on disc-query bags (as SPEC.md stage 4). Returns (best aggregator, best clinical_score)."""
    ag = cfg.aggregate
    agg = GatedAttentionMIL(int(cfg.model.dim), 128, 0.2, int(cfg.data.n_levels)).to(device)
    weighting = TaskWeighting(cfg.loss).to(device)
    params = list(agg.parameters()) + list(weighting.parameters())
    opt = torch.optim.AdamW(params, lr=float(ag.lr), weight_decay=0.01)
    pos_weight = pos_weight_for(cfg).to(device)
    stopper, best_state, history = EarlyStopper(int(ag.patience)), None, []
    bs, epochs = 64, int(ag.epochs)
    n_b = max((len(tr_bags) + bs - 1) // bs, 1)
    for epoch in range(epochs):
        if stopper.should_stop:
            break
        agg.train()
        gen = torch.Generator().manual_seed(int(cfg.seed) + epoch)
        order = torch.randperm(len(tr_bags), generator=gen).tolist()
        tot = 0.0
        for bi in range(n_b):
            for g in opt.param_groups:
                g["lr"] = float(ag.lr) * lr_factor(epoch + (bi + 1) / n_b, epochs, 0, 0.01)
            chunk = [tr_bags[j] for j in order[bi * bs:(bi + 1) * bs]]
            x, mask, lab = collate_bags(chunk, 0.3, gen, device)
            loss, _ = weighting(mil_losses(agg(x, mask), lab, pos_weight, cfg.loss))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss.detach())
        met = eval_bags(agg, va_bags, bs, device)
        score = float(met["clinical_score"])
        if stopper.update(score):
            best_state = {k: v.clone() for k, v in agg.state_dict().items()}
        history.append({"epoch": epoch + 1, "loss": tot / n_b, "clinical_score": score})
        log.info(f"[mil] epoch {epoch + 1}/{epochs} loss={tot / n_b:.4f} clinical_score={score:.4f}")
    pd.DataFrame(history).to_csv(out / "history_mil.csv", index=False)
    if best_state is not None:
        agg.load_state_dict(best_state)
    return agg.eval(), stopper.best


# ----------------------------------------------------------------------------- stages 4 and 6
def train_cached(cfg: Config) -> Dict[str, object]:
    """S4 (stage==4): report decoder on mean-pooled embeddings. S6 (stage==6): MIL + report fine-tuning.

    The model is frozen except the report decoder. Ablations: use_cls=false -> no MIL, report uses mean-pooled
    query embeddings; use_report=false -> only the MIL part runs.
    """
    stage = int(cfg.train.stage)
    out = Path(cfg.output_dir) / cfg.experiment
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    write_json(cfg.to_dict(), out / "config.json")
    write_env_json(out, cfg)
    seed_everything(int(cfg.seed))
    device = get_device(cfg.device)
    amp_ctx, _ = autocast_ctx(device, bool(cfg.train.amp))
    model = SpineUni(cfg).to(device)
    load_init(model, cfg.train.init_from, log)
    for p in model.parameters():
        p.requires_grad_(False)
    if model.report is not None:
        for p in model.report.parameters():
            p.requires_grad_(True)
    model.eval()

    cache_tr, cache_va = out / "bags_train.pt", out / "bags_val.pt"
    if cache_tr.exists() and cache_va.exists():
        tr_bags, va_bags = torch.load(cache_tr, weights_only=False), torch.load(cache_va, weights_only=False)
    else:
        tr_bags = extract_bags(model, cfg, "train", 1 + int(cfg.aggregate.aug_passes), device, amp_ctx, log)
        va_bags = extract_bags(model, cfg, "val", 1, device, amp_ctx, log)
        atomic_save(tr_bags, cache_tr), atomic_save(va_bags, cache_va)
    if not tr_bags or not va_bags:
        raise RuntimeError("no disc bags extracted (is the detection stage trained / are there labelled discs?)")
    store, grad = SeriesStore(cfg.data.root), L.load_gradings(Path(cfg.data.root) / "radiological_gradings.csv")
    refs = {pid: reference_fields(store, grad, pid) for pid in load_split(cfg, "val")}
    result: Dict[str, object] = {"stage": stage}
    agg, mil_score = None, float("nan")
    use_mil = stage == 6 and model.use_cls
    if use_mil:
        agg, mil_score = train_mil(cfg, tr_bags, va_bags, device, log, out)
    rep_score = float("nan")
    if model.report is not None:
        mode = "mil" if use_mil else "mean"
        tr_items = disc_embeddings(tr_bags, mode, agg, device)
        va_items = [i for i in disc_embeddings(va_bags, mode, agg, device) if i["pass"] == 0]
        rep_score = train_report(model, tr_items, va_items, refs, cfg, device, log, out, f"s{stage}")["best"]
    score = float(np.nanmean([mil_score, rep_score])) if not (np.isnan(mil_score) and np.isnan(rep_score)) else float("nan")
    ckpt = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 1, "score": score, "stage": stage,
            "clinical_score": mil_score, "report_acc": rep_score}
    if agg is not None:
        ckpt["aggregator"] = agg.state_dict()
    atomic_save(ckpt, out / "best.pt")
    (out / "DONE").write_text("done\n")
    log.info(f"finished stage {stage}: clinical_score={mil_score:.4f} report_acc={rep_score:.4f}")
    return {"best_score": score, "out_dir": str(out)}
