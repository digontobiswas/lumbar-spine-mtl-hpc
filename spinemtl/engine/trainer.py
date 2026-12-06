"""Training for stages 1-3 (segmentation, clinical heads on a frozen backbone, joint fine-tuning)."""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from spinemtl.utils import atomic_save
from torch.utils.data import DataLoader

from ..config import Config
from ..data import labels as L
from ..data.dataset import SliceDataset, load_split
from ..losses.clinical import corn_decode, corn_loss, level_loss, pathology_loss
from ..losses.seg import segmentation_loss
from ..losses.weighting import TaskWeighting
from ..models.multitask import SpineMTNet
from ..models.regions import GTRegions, Regions
from ..utils import count_params, get_device, seed_everything, setup_logger, to_device, write_json
from .metrics import ClinicalAccumulator
from .schedule import EarlyStopper, lr_factor


# ----------------------------------------------------------------------------- shared helpers
def autocast_ctx(device: torch.device, amp: bool):
    """(autocast context, GradScaler enabled flag). bf16 when the GPU supports it, else fp16 + scaler."""
    if device.type != "cuda" or not amp:
        return contextlib.nullcontext(), False
    bf16 = torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16), not bf16


def gt_regions(batch: Dict[str, torch.Tensor]) -> GTRegions:
    """Ground-truth disc description of a (device) batch."""
    return GTRegions(batch["inst"], batch["disc_ids"], batch["disc_valid"])


def align_labels(batch: Dict[str, torch.Tensor], reg: Regions):
    """Per-region labels (path (B,D,7), pfirr (B,D), level (B,D)) and an `ok` mask.

    For predicted regions the labels are taken from the matched GT disc slot; unmatched regions are ignored.
    """
    safe = reg.matched.clamp(min=0)
    ok = reg.valid & (reg.matched >= 0)
    path = torch.gather(batch["path"], 1, safe[..., None].expand(-1, -1, 7))
    pfirr = torch.gather(batch["pfirr"], 1, safe)
    level = torch.gather(batch["level"], 1, safe)
    return path, pfirr, level, ok


def clinical_losses(out: Dict[str, torch.Tensor], batch, reg: Regions, pos_weight: torch.Tensor, lc
                    ) -> Dict[str, Optional[torch.Tensor]]:
    """Pathology / Pfirrmann / level losses over the valid, matched discs of the batch."""
    path, pfirr, level, ok = align_labels(batch, reg)
    if not bool(ok.any()):
        return {}
    return {"pathology": pathology_loss(out["path"][ok], path[ok], pos_weight),
            "pfirrmann": corn_loss(out["corn"][ok], pfirr[ok]),
            "level": level_loss(out["level"][ok], level[ok], lc.level_label_smoothing)}


def collect_clinical(acc: ClinicalAccumulator, out: Dict[str, torch.Tensor], batch, reg: Regions) -> None:
    """Add the clinical predictions of valid, matched discs to an accumulator."""
    path, pfirr, level, ok = align_labels(batch, reg)
    if not bool(ok.any()):
        return
    grade, _ = corn_decode(out["corn"][ok])
    acc.add(torch.sigmoid(out["path"][ok].float()).cpu().numpy(), path[ok].cpu().numpy(), grade.cpu().numpy(),
            pfirr[ok].cpu().numpy(), out["level"][ok].argmax(1).cpu().numpy(), level[ok].cpu().numpy())


def pos_weight_for(cfg) -> torch.Tensor:
    """BCE pos_weight from the TRAIN patients' gradings."""
    grad = L.load_gradings(Path(cfg.data.root) / "radiological_gradings.csv")
    return torch.from_numpy(L.compute_pos_weights(grad, load_split(cfg, "train")))


def pooling_mode(cfg) -> str:
    return "soft" if cfg.train.soft_pool else "hard"


def load_init(model: torch.nn.Module, path: str, logger) -> None:
    """Load weights (strict=False) from a checkpoint and log missing / unexpected keys."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    res = model.load_state_dict(ckpt["model"], strict=False)
    logger.info(f"init_from {path}: {len(res.missing_keys)} missing keys, {len(res.unexpected_keys)} unexpected keys")
    if res.missing_keys:
        logger.info("  missing (first 8): " + ", ".join(res.missing_keys[:8]))
    if res.unexpected_keys:
        logger.info("  unexpected (first 8): " + ", ".join(res.unexpected_keys[:8]))


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def validate(model: SpineMTNet, loader: DataLoader, cfg, device: torch.device, amp_ctx) -> Dict[str, float]:
    """Pooled 2D disc Dice over val slices + clinical metrics on val discs with GT regions."""
    model.eval()
    inter = pred_sum = gt_sum = 0.0
    acc = ClinicalAccumulator()
    pooling = pooling_mode(cfg)
    for batch in loader:
        batch = to_device(batch, device)
        with amp_ctx:
            coarse = None
            if model.disc_former is not None:
                tok = model.extract_tokens(batch["x"], gt_regions(batch), pooling)
                coarse = tok["logits"]
                collect_clinical(acc, tok, batch, gt_regions(batch).to_regions())
            if model.dtf is not None or coarse is None:
                final = model(batch["x"], mode="infer")["final"]
            else:
                final = coarse
        pred = final.float().argmax(1) == model.disc_idx
        gt = batch["seg"] == model.disc_idx
        inter += float((pred & gt).sum())
        pred_sum += float(pred.sum())
        gt_sum += float(gt.sum())
    dice = 2.0 * inter / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 0.0
    metrics = {"val_dice": dice}
    if model.disc_former is not None:
        clin = acc.compute()
        metrics.update({k: clin[k] for k in ("clinical_score", "mean_auroc", "pfirrmann_qwk", "level_acc")})
        metrics["composite"] = 0.5 * dice + 0.5 * clin["clinical_score"]
    return metrics


# ----------------------------------------------------------------------------- main loop
def _param_groups(model: SpineMTNet, weighting: TaskWeighting, cfg):
    lr = float(cfg.train.lr)
    bb_lr = lr * float(cfg.train.backbone_lr_mult) if int(cfg.train.stage) == 3 else lr
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    other = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": backbone, "lr": bb_lr, "base_lr": bb_lr},
              {"params": other, "lr": lr, "base_lr": lr}]
    wparams = list(weighting.parameters())
    if wparams:
        groups.append({"params": wparams, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    return [g for g in groups if g["params"]]


def train(cfg: Config) -> Dict[str, object]:
    """Train stage 1, 2 or 3 as selected by cfg.train.stage. Resumes from last.pt when present."""
    stage = int(cfg.train.stage)
    out = Path(cfg.output_dir) / cfg.experiment
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    write_json(cfg.to_dict(), out / "config.json")
    seed_everything(int(cfg.seed))
    device = get_device(cfg.device)
    amp_ctx, use_scaler = autocast_ctx(device, bool(cfg.train.amp))
    log.info(f"experiment={cfg.experiment} stage={stage} device={device} seg_target={cfg.data.seg_target}")

    train_ds = SliceDataset(cfg, "train", train=True)
    val_ds = SliceDataset(cfg, "val", train=False)
    log.info(f"train slices={len(train_ds)} val slices={len(val_ds)}")
    gen = torch.Generator()
    nw = int(cfg.data.num_workers)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, int(cfg.data.batch_size), shuffle=True, num_workers=nw, generator=gen,
                              pin_memory=pin)
    val_loader = DataLoader(val_ds, int(cfg.data.batch_size), shuffle=False, num_workers=nw, pin_memory=pin)

    model = SpineMTNet(cfg).to(device)
    log.info(f"parameters: {count_params(model) / 1e6:.2f} M (backbone {count_params(model.backbone) / 1e6:.2f} M)")
    last_path, best_path = out / "last.pt", out / "best.pt"
    resume = last_path.exists()
    if not resume and cfg.train.init_from:
        load_init(model, cfg.train.init_from, log)
    if stage == 2:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        log.info("backbone frozen (eval-mode norms/dropout)")

    weighting = TaskWeighting(cfg.loss).to(device)
    optim = torch.optim.AdamW(_param_groups(model, weighting, cfg), weight_decay=float(cfg.train.weight_decay))
    scaler = (torch.amp.GradScaler("cuda", enabled=use_scaler) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_scaler))
    stopper = EarlyStopper(int(cfg.train.patience))
    pos_weight = pos_weight_for(cfg) if model.disc_former is not None else None
    history: List[dict] = []
    start = 0
    if resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        weighting.load_state_dict(ck["weighting"])
        optim.load_state_dict(ck["optim"])
        scaler.load_state_dict(ck["scaler"])
        stopper.best, stopper.bad = ck["best"], ck["bad"]
        history, start = ck["history"], ck["epoch"] + 1
        log.info(f"resumed from {last_path} at epoch {start}")

    epochs, monitor = int(cfg.train.epochs), cfg.train.monitor
    pooling = pooling_mode(cfg)
    n_it = max(len(train_loader), 1)
    for epoch in range(start, epochs):
        if stopper.should_stop:
            log.info("early stopping (restored state)")
            break
        t0 = time.time()
        model.train()
        if stage == 2:
            model.backbone.eval()
        gen.manual_seed(int(cfg.seed) + epoch)
        ramp = int(cfg.train.clinical_rampup_epochs)
        rho = min(1.0, (epoch + 1) / ramp) if (stage == 3 and ramp > 0) else 1.0  # epochs are 1-indexed here
        sums: Dict[str, float] = {}
        for it, batch in enumerate(train_loader):
            factor = lr_factor(epoch + (it + 1) / n_it, epochs, int(cfg.train.warmup_epochs), float(cfg.train.min_lr_ratio))
            for g in optim.param_groups:
                g["lr"] = g["base_lr"] * factor
            batch = to_device(batch, device)
            with amp_ctx:
                res = model(batch["x"], gt_regions(batch), mode="train", pooling=pooling)
            losses: Dict[str, Optional[torch.Tensor]] = {}
            if stage != 2:
                losses["seg"], _ = segmentation_loss(res, batch["seg"], batch["wmap"], model.disc_idx, cfg.loss)
            if res["regions"] is not None:
                losses.update(clinical_losses(res, batch, res["regions"], pos_weight.to(device), cfg.loss))
            if all(v is None for v in losses.values()):
                continue  # e.g. stage 2 batch without any labelled disc
            total, logs = weighting(losses, rho)
            optim.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g["params"]], float(cfg.train.grad_clip))
            scaler.step(optim)
            scaler.update()
            logs["loss_total"] = float(total.detach())
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
        row = {"epoch": epoch + 1, "lr": optim.param_groups[0]["lr"], "rho": rho,
               **{k: v / n_it for k, v in sums.items() if not k.startswith("s_")},
               **{k: v / n_it for k, v in sums.items() if k.startswith("s_")}}
        row.update(validate(model, val_loader, cfg, device, amp_ctx))
        row["time_s"] = time.time() - t0
        score = float(row[monitor])
        improved = stopper.update(score)
        history.append(row)
        ckpt = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch + 1, "score": score,
                "weighting": weighting.state_dict()}
        if improved:
            atomic_save(ckpt, best_path)
        atomic_save({**ckpt, "optim": optim.state_dict(), "scaler": scaler.state_dict(), "best": stopper.best,
                    "bad": stopper.bad, "history": history, "epoch": epoch}, last_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log.info(f"epoch {epoch + 1}/{epochs} loss={row['loss_total']:.4f} {monitor}={score:.4f}"
                 f"{' *' if improved else ''} ({row['time_s']:.0f}s)")
    if not best_path.exists():  # e.g. zero epochs configured
        atomic_save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 0, "score": float("nan")}, best_path)
    (out / "DONE").write_text("done\n")
    log.info(f"finished: best {monitor}={stopper.best:.4f}")
    return {"best_score": stopper.best, "out_dir": str(out)}


def run_stage(cfg: Config) -> Dict[str, object]:
    """Dispatch on cfg.train.stage (1-3 -> trainer, 4 -> MIL aggregation)."""
    if int(cfg.train.stage) == 4:
        from .aggregate import train_aggregator
        return train_aggregator(cfg)
    return train(cfg)
