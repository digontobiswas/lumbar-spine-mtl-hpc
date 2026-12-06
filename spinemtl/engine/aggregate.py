"""Stage 4: extract per-slice disc tokens with the frozen S3 model and train the gated-attention MIL aggregator."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from spinemtl.utils import atomic_save
from torch.utils.data import DataLoader

from ..config import Config
from ..data.dataset import SliceDataset
from ..losses.clinical import corn_decode, corn_loss, level_loss, pathology_loss
from ..losses.weighting import TaskWeighting
from ..models.aggregator import GatedAttentionMIL
from ..models.multitask import SpineMTNet
from ..utils import count_params, get_device, seed_everything, setup_logger, to_device, write_json
from .metrics import ClinicalAccumulator
from .schedule import EarlyStopper, lr_factor
from .trainer import autocast_ctx, gt_regions, pooling_mode, pos_weight_for

Bag = Dict[str, object]  # {"tokens": (S,dim) tensor, "path": (7,), "pfirr": int, "level": int}


@torch.no_grad()
def extract_bags(model: SpineMTNet, cfg, split: str, passes: int, device: torch.device, amp_ctx, log) -> List[Bag]:
    """Bags per (pass, patient, disc k). Pass 0 is clean; further passes use the training augmentation."""
    bags: Dict[Tuple[int, int, int], Bag] = {}
    for p in range(passes):
        ds = SliceDataset(cfg, split, train=(p > 0), empty_ratio=0.0)
        loader = DataLoader(ds, int(cfg.data.batch_size), shuffle=False, num_workers=int(cfg.data.num_workers))
        for batch in loader:
            batch = to_device(batch, device)
            with amp_ctx:
                out = model.extract_tokens(batch["x"], gt_regions(batch), pooling_mode(cfg))
            tokens = out["tokens"].float().cpu()
            ids, valid = batch["disc_ids"].cpu(), batch["disc_valid"].cpu()
            pats = batch["meta"]["patient"]
            for b in range(ids.shape[0]):
                for d in range(ids.shape[1]):
                    if not bool(valid[b, d]):
                        continue
                    key = (p, int(pats[b]), int(ids[b, d]))
                    bag = bags.setdefault(key, {"tokens": [], "path": batch["path"][b, d].cpu(),
                                                "pfirr": int(batch["pfirr"][b, d]), "level": int(batch["level"][b, d])})
                    bag["tokens"].append(tokens[b, d])
    out_bags = []
    for bag in bags.values():
        bag["tokens"] = torch.stack(bag["tokens"])
        out_bags.append(bag)
    log.info(f"{split}: {len(out_bags)} bags from {passes} pass(es), mean slices/bag "
             f"{np.mean([len(b['tokens']) for b in out_bags]) if out_bags else 0:.1f}")
    return out_bags


def collate_bags(bags: List[Bag], slice_drop: float, gen: torch.Generator, device: torch.device):
    """Pad bags to (B,S,dim) + mask; optionally drop `slice_drop` of each bag's slices (keeping >= 1)."""
    items = []
    for bag in bags:
        t = bag["tokens"]
        if slice_drop > 0 and len(t) > 1:
            keep = torch.rand(len(t), generator=gen) >= slice_drop
            if not bool(keep.any()):
                keep[int(torch.randint(len(t), (1,), generator=gen))] = True
            t = t[keep]
        items.append(t)
    smax = max(len(t) for t in items)
    x = torch.zeros(len(items), smax, items[0].shape[1])
    mask = torch.zeros(len(items), smax, dtype=torch.bool)
    for i, t in enumerate(items):
        x[i, :len(t)], mask[i, :len(t)] = t, True
    lab = {"path": torch.stack([b["path"] for b in bags]), "pfirr": torch.tensor([b["pfirr"] for b in bags]),
           "level": torch.tensor([b["level"] for b in bags])}
    return x.to(device), mask.to(device), {k: v.to(device) for k, v in lab.items()}


def mil_losses(out, lab, pos_weight, lc) -> Dict[str, torch.Tensor]:
    """Pathology / Pfirrmann / level losses for bag-level outputs."""
    return {"pathology": pathology_loss(out["path"], lab["path"], pos_weight),
            "pfirrmann": corn_loss(out["corn"], lab["pfirr"]),
            "level": level_loss(out["level"], lab["level"], lc.level_label_smoothing)}


@torch.no_grad()
def eval_bags(agg: GatedAttentionMIL, bags: List[Bag], bs: int, device: torch.device) -> Dict[str, float]:
    """Clinical metrics of the aggregator over bags (no slice dropping)."""
    agg.eval()
    acc = ClinicalAccumulator()
    gen = torch.Generator().manual_seed(0)
    for i in range(0, len(bags), bs):
        chunk = bags[i:i + bs]
        x, mask, lab = collate_bags(chunk, 0.0, gen, device)
        out = agg(x, mask)
        # outputs can be bf16/fp16 (autocast or cached half-precision tokens); numpy has no bf16
        out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
        grade, _ = corn_decode(out["corn"])
        acc.add(torch.sigmoid(out["path"]).cpu().numpy(), lab["path"].cpu().numpy(), grade.cpu().numpy(),
                lab["pfirr"].cpu().numpy(), out["level"].argmax(1).cpu().numpy(), lab["level"].cpu().numpy())
    return acc.compute()


def train_aggregator(cfg: Config) -> Dict[str, object]:
    """Stage 4. Needs cfg.train.init_from = S3 best.pt; writes a self-contained best.pt (S3 model + aggregator)."""
    out = Path(cfg.output_dir) / cfg.experiment
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    seed_everything(int(cfg.seed))
    device = get_device(cfg.device)
    amp_ctx, _ = autocast_ctx(device, bool(cfg.train.amp))
    s3 = torch.load(cfg.train.init_from, map_location="cpu", weights_only=False)
    cfg["model"] = Config(s3["config"]["model"])  # architecture comes from the S3 checkpoint
    write_json(cfg.to_dict(), out / "config.json")
    model = SpineMTNet(cfg).to(device)
    model.load_state_dict(s3["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log.info(f"stage 4 from {cfg.train.init_from} (S3 epoch {s3.get('epoch')}); backbone+DiscFormer+DTF frozen")

    ag = cfg.aggregate
    cache_tr, cache_va = out / "bags_train.pt", out / "bags_val.pt"
    if cache_tr.exists() and cache_va.exists():
        tr_bags, va_bags = torch.load(cache_tr, weights_only=False), torch.load(cache_va, weights_only=False)
        log.info("loaded cached bags")
    else:
        tr_bags = extract_bags(model, cfg, "train", 1 + int(ag.aug_passes), device, amp_ctx, log)
        va_bags = extract_bags(model, cfg, "val", 1, device, amp_ctx, log)
        atomic_save(tr_bags, cache_tr)
        atomic_save(va_bags, cache_va)
    if not tr_bags or not va_bags:
        raise RuntimeError("no bags extracted (empty train or val split?)")

    agg = GatedAttentionMIL(int(cfg.model.disc.dim), int(ag.hidden), float(ag.dropout), int(cfg.data.n_levels)).to(device)
    weighting = TaskWeighting(cfg.loss).to(device)
    log.info(f"aggregator parameters: {count_params(agg) / 1e3:.1f} K")
    params = list(agg.parameters())
    groups = [{"params": params, "lr": float(ag.lr), "base_lr": float(ag.lr)}]
    if list(weighting.parameters()):
        groups.append({"params": list(weighting.parameters()), "lr": float(ag.lr), "base_lr": float(ag.lr), "weight_decay": 0.0})
    optim = torch.optim.AdamW(groups, weight_decay=float(ag.weight_decay))
    pos_weight = pos_weight_for(cfg).to(device)
    stopper, history = EarlyStopper(int(ag.patience)), []
    best_path, last_path = out / "best.pt", out / "last.pt"
    start = 0
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        agg.load_state_dict(ck["aggregator"])
        weighting.load_state_dict(ck["weighting"])
        optim.load_state_dict(ck["optim"])
        stopper.best, stopper.bad, history, start = ck["best"], ck["bad"], ck["history"], ck["epoch"] + 1
        log.info(f"resumed at epoch {start}")

    bs, epochs = int(ag.batch_bags), int(ag.epochs)
    n_batches = max((len(tr_bags) + bs - 1) // bs, 1)
    for epoch in range(start, epochs):
        if stopper.should_stop:
            break
        t0 = time.time()
        agg.train()
        gen = torch.Generator().manual_seed(int(cfg.seed) + epoch)
        order = torch.randperm(len(tr_bags), generator=gen).tolist()
        tot = 0.0
        for bi in range(n_batches):
            factor = lr_factor(epoch + (bi + 1) / n_batches, epochs, int(cfg.train.warmup_epochs), float(cfg.train.min_lr_ratio))
            for g in optim.param_groups:
                g["lr"] = g["base_lr"] * factor
            chunk = [tr_bags[j] for j in order[bi * bs:(bi + 1) * bs]]
            x, mask, lab = collate_bags(chunk, float(ag.slice_drop), gen, device)
            loss, _ = weighting(mil_losses(agg(x, mask), lab, pos_weight, cfg.loss))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(cfg.train.grad_clip))
            optim.step()
            tot += float(loss.detach())
        metrics = eval_bags(agg, va_bags, bs, device)
        score = float(metrics["clinical_score"])
        improved = stopper.update(score)
        row = {"epoch": epoch + 1, "loss_total": tot / n_batches, "lr": optim.param_groups[0]["lr"],
               **{k: metrics[k] for k in ("clinical_score", "mean_auroc", "pfirrmann_qwk", "level_acc")},
               "time_s": time.time() - t0}
        history.append(row)
        if improved:
            atomic_save({"model": s3["model"], "aggregator": agg.state_dict(), "config": cfg.to_dict(),
                        "epoch": epoch + 1, "score": score, "stage": 4}, best_path)
        atomic_save({"aggregator": agg.state_dict(), "weighting": weighting.state_dict(), "optim": optim.state_dict(),
                    "best": stopper.best, "bad": stopper.bad, "history": history, "epoch": epoch}, last_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log.info(f"epoch {epoch + 1}/{epochs} loss={row['loss_total']:.4f} clinical_score={score:.4f}{' *' if improved else ''}")
    if not best_path.exists():
        atomic_save({"model": s3["model"], "aggregator": agg.state_dict(), "config": cfg.to_dict(), "epoch": 0,
                    "score": float("nan"), "stage": 4}, best_path)
    (out / "DONE").write_text("done\n")
    log.info(f"finished: best clinical_score={stopper.best:.4f}")
    return {"best_score": stopper.best, "out_dir": str(out)}
