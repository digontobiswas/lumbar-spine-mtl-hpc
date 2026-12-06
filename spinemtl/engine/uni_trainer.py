"""SpineUni staged training, S1-S5 (S4 and S6 use cached embeddings and live in uni_cached.py)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from spinemtl.utils import atomic_save
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..config import Config
from ..data.report import PAD_ID, build_report, encode, fields_from_labels
from ..data.uni_dataset import UniSliceDataset
from ..losses.clinical import corn_decode
from ..losses.seg import segmentation_loss
from ..losses.uni import UniWeighting, disc_pairs, grading_losses, report_loss, set_loss
from ..models.spineuni import SpineUni
from ..models.spineuni.matcher import match_batch
from ..models.spineuni.text import TASK_DET, TASK_GRADE
from ..utils import count_params, get_device, seed_everything, setup_logger, to_device, write_json
from .metrics import ClinicalAccumulator
from .repro import set_deterministic, write_env_json
from .schedule import EarlyStopper, lr_factor
from .trainer import autocast_ctx, load_init, pos_weight_for
from . import uni_metrics as UM
from ..models.spineuni.boxes import cxcywh_to_xyxy


# ----------------------------------------------------------------------------- optimisers
class MultiOptim:
    """A SGD and/or AdamW optimiser stepped together; every param group stores its `base_lr`."""

    def __init__(self, groups: List[dict], cfg):
        t = cfg.train
        self.opts: Dict[str, torch.optim.Optimizer] = {}
        for kind in ("sgd", "adamw"):
            gs = [{"params": g["params"], "lr": g["lr"], "base_lr": g["lr"]} for g in groups if g["kind"] == kind and g["params"]]
            if not gs:
                continue
            self.opts[kind] = (torch.optim.SGD(gs, lr=gs[0]["lr"], momentum=float(t.momentum), nesterov=True,
                                               weight_decay=float(t.sgd_weight_decay)) if kind == "sgd"
                               else torch.optim.AdamW(gs, lr=gs[0]["lr"], weight_decay=float(t.weight_decay)))

    def params(self):
        return [p for o in self.opts.values() for g in o.param_groups for p in g["params"]]

    def set_factor(self, f: float) -> None:
        for o in self.opts.values():
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * f

    def zero_grad(self) -> None:
        for o in self.opts.values():
            o.zero_grad(set_to_none=True)

    def state_dict(self):
        return {k: o.state_dict() for k, o in self.opts.items()}

    def load_state_dict(self, sd) -> None:
        for k, o in self.opts.items():
            o.load_state_dict(sd[k])


def stage_groups(model: SpineUni, cfg, stage: int) -> Tuple[List[dict], List[torch.nn.Module]]:
    """(param groups with optimiser kind and lr, frozen modules) of a stage. See SPEC_SPINEUNI section 6."""
    t = cfg.train
    lr, kind = float(t.lr), t.optim
    ps = lambda *mods: [p for m in mods for p in m.parameters()]
    if stage == 1:
        return [{"params": ps(model.backbone), "kind": kind, "lr": lr}], []
    former_core = [p for n, p in model.former.named_parameters() if not n.startswith("grading.")]
    grading = ps(model.former.grading)
    if stage == 2:
        return [{"params": ps(model.pixel_decoder, model.text) + former_core, "kind": kind, "lr": lr}], [model.backbone]
    if stage == 3:
        groups = [{"params": ps(model.text) + former_core, "kind": kind, "lr": lr * 0.1}]
        if model.use_cls:
            groups.append({"params": grading, "kind": kind, "lr": lr})
        return groups, [model.backbone, model.pixel_decoder]
    if stage == 5:
        others = ps(model.pixel_decoder, model.text) + former_core + (grading if model.use_cls else [])
        if model.report is not None:
            others += ps(model.report)
        return [{"params": ps(model.backbone), "kind": "sgd", "lr": float(t.backbone_lr)},
                {"params": others, "kind": kind, "lr": lr}], []
    raise ValueError(f"stage {stage} has no gradient groups here")


def set_frozen(model: SpineUni, frozen: List[torch.nn.Module]) -> None:
    """Disable gradients of the frozen modules."""
    for m in frozen:
        for p in m.parameters():
            p.requires_grad_(False)


def lr_for(cfg, progress: float, epochs: int) -> float:
    """Schedule multiplier: poly (1-e/E)^0.9 or warm-up + cosine."""
    if cfg.train.schedule == "poly":
        return max(1.0 - progress / max(epochs, 1), 0.0) ** 0.9
    return lr_factor(progress, epochs, int(cfg.train.warmup_epochs), 0.01)


# ----------------------------------------------------------------------------- losses of one batch
def slice_report_loss(model: SpineUni, q: dict, matches, batch) -> Optional[torch.Tensor]:
    """Report CE on a per-SLICE template report of the discs visible in each slice (S5 joint stage)."""
    bi, qi, ti = disc_pairs(matches, batch)
    embs, ks, toks = [], [], []
    for b in range(batch["x"].shape[0]):
        sel = (bi == b).nonzero()[:, 0]
        if sel.numel() == 0:
            continue
        slots = ti[sel]
        k = batch["obj_k"][b, slots]
        order = torch.argsort(k)
        fields = fields_from_labels(k[order].tolist(), batch["obj_path"][b, slots][order].tolist(),
                                    batch["obj_pfirr"][b, slots][order].tolist())
        if not fields:
            continue
        toks.append(torch.tensor(encode(build_report(fields), model.report.max_len)))
        embs.append(q["embed"][b, qi[sel]][order])
        ks.append(k[order])
    if not toks:
        return None
    dev, m_max = batch["x"].device, max(len(e) for e in embs)
    emb = torch.zeros(len(embs), m_max, embs[0].shape[-1], device=dev, dtype=embs[0].dtype)
    kk = torch.zeros(len(embs), m_max, dtype=torch.long, device=dev)
    mask = torch.zeros(len(embs), m_max, dtype=torch.bool, device=dev)
    for i, (e, k) in enumerate(zip(embs, ks)):
        emb[i, :len(e)], kk[i, :len(e)], mask[i, :len(e)] = e, k, True
    tok = torch.nn.utils.rnn.pad_sequence(toks, batch_first=True, padding_value=PAD_ID).to(dev)
    mem, pad = model.report_memory(emb, kk, mask)
    return report_loss(model.report(tok, mem, pad), tok)


def cls_term(g: Dict[str, Optional[torch.Tensor]], fw) -> Optional[torch.Tensor]:
    """Weighted sum of the available grading losses (pathology / pfirrmann / level fixed weights)."""
    terms = [float(fw[k]) * v for k, v in (("pathology", g.get("pathology")), ("pfirrmann", g.get("pfirrmann")),
                                           ("level", g.get("level"))) if v is not None]
    return sum(terms) if terms else None


def batch_losses(model: SpineUni, batch, cfg, stage: int, task: int, pos_weight, frozen_bb: bool
                 ) -> Dict[str, Optional[torch.Tensor]]:
    """Task losses (seg / det / cls / rep) of one batch for a training stage."""
    if frozen_bb:
        with torch.no_grad():
            bb = model.encode(batch["x"])
    else:
        bb = model.encode(batch["x"])
    losses: Dict[str, Optional[torch.Tensor]] = {}
    if stage in (1, 5):
        res = {"logits": bb["logits"], "ds": bb["ds"], "boundary": bb["boundary"], "refined": None}
        losses["seg"], _ = segmentation_loss(res, batch["seg"], batch["wmap"], model.disc_idx, cfg.loss)
    if stage in (2, 3, 5):
        q = model.query_forward(bb, task)
        losses["det"], _, matches = set_loss(q["layers"], batch, cfg.loss)
        if model.use_cls and stage in (3, 5):
            losses["cls"] = cls_term(grading_losses(q["grading"], matches, batch, pos_weight, cfg.loss), cfg.loss.fixed_weights)
        if model.report is not None and stage == 5 and float(cfg.loss.lambda_rep) > 0:
            losses["rep"] = slice_report_loss(model, q, matches, batch)
    return losses


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def validate(model: SpineUni, loader: DataLoader, cfg, device, amp_ctx, stage: int, pos_weight) -> Dict[str, float]:
    """val_dice (dense, pooled 2D), and for stages >= 2: val_set_loss, val_ap50_disc, clinical_score, composite."""
    model.eval()
    inter = psum = gsum = 0.0
    set_ls: List[float] = []
    dets: List[UM.Det] = []
    gts: Dict[int, np.ndarray] = {}
    acc, img_id = ClinicalAccumulator(), 0
    use_q = model.use_former and stage >= 2
    for batch in loader:
        batch = to_device(batch, device)
        with amp_ctx:
            bb = model.encode(batch["x"])
            if use_q:
                qd = model.query_forward(bb, TASK_DET)
                sl, _, _ = set_loss(qd["layers"], batch, cfg.loss)
                set_ls.append(float(sl))
                prob = qd["layers"][-1]["logits"].float().softmax(-1)
                boxes = cxcywh_to_xyxy(qd["layers"][-1]["boxes"].float()).cpu().numpy()
                for b in range(prob.shape[0]):
                    for j in range(prob.shape[1]):
                        c = int(prob[b, j, :3].argmax())
                        if c == 0:
                            dets.append((img_id, float(prob[b, j, 0]), boxes[b, j]))
                    sel = (batch["obj_valid"][b] & (batch["obj_cls"][b] == 0)).cpu().numpy()
                    gts[img_id] = cxcywh_to_xyxy(batch["obj_box"][b][torch.from_numpy(sel).to(device)]).cpu().numpy()
                    img_id += 1
                if model.use_cls and stage in (3, 5):
                    qg = model.query_forward(bb, TASK_GRADE)
                    matches = match_batch(qg["layers"][-1], batch)
                    bi, qi, ti = disc_pairs(matches, batch)
                    if bi.numel():
                        g = qg["grading"]
                        grade, _ = corn_decode(g["corn"][bi, qi])
                        acc.add(torch.sigmoid(g["path"][bi, qi].float()).cpu().numpy(), batch["obj_path"][bi, ti].cpu().numpy(),
                                grade.cpu().numpy(), batch["obj_pfirr"][bi, ti].cpu().numpy(),
                                g["level"][bi, qi].argmax(1).cpu().numpy(), batch["obj_level"][bi, ti].cpu().numpy())
        pred = bb["logits"].float().argmax(1) == model.disc_idx
        gt = batch["seg"] == model.disc_idx
        inter, psum, gsum = inter + float((pred & gt).sum()), psum + float(pred.sum()), gsum + float(gt.sum())
    m = {"val_dice": 2 * inter / (psum + gsum) if psum + gsum > 0 else 0.0}
    if use_q:
        m["val_set_loss"] = float(np.mean(set_ls)) if set_ls else float("nan")
        ap = UM.average_precision(dets, gts, 0.5)
        m["val_ap50_disc"] = ap if np.isfinite(ap) else -m["val_set_loss"]   # fallback: negative set loss
    if acc.parts:
        clin = acc.compute()
        m.update({k: clin[k] for k in ("clinical_score", "mean_auroc", "pfirrmann_qwk", "level_acc")})
        m["composite"] = 0.5 * m["val_dice"] + 0.5 * clin["clinical_score"]
    elif stage in (3, 5):
        m["clinical_score"], m["composite"] = 0.0, 0.5 * m["val_dice"]
    return m


# ----------------------------------------------------------------------------- main loop
def build_uni_model(cfg, device) -> SpineUni:
    return SpineUni(cfg).to(device)


def train_stage(cfg: Config) -> Dict[str, object]:
    """Train S1, S2, S3 or S5 (cfg.train.stage). Resumable from last.pt; writes best.pt, history.csv, DONE."""
    stage = int(cfg.train.stage)
    out = Path(cfg.output_dir) / cfg.experiment
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out / "log.txt")
    write_json(cfg.to_dict(), out / "config.json")
    write_env_json(out, cfg)
    set_deterministic(bool(cfg.train.deterministic))
    seed_everything(int(cfg.seed))
    device = get_device(cfg.device)
    amp_ctx, use_scaler = autocast_ctx(device, bool(cfg.train.amp))
    log.info(f"experiment={cfg.experiment} stage={stage} device={device} seg_target={cfg.data.seg_target}")

    train_ds = UniSliceDataset(cfg, "train", train=True)
    val_ds = UniSliceDataset(cfg, "val", train=False)
    bs, nw = int(cfg.data.batch_size), int(cfg.data.num_workers)
    log.info(f"train slices={len(train_ds)} val slices={len(val_ds)}")
    weights = np.where(train_ds.has_disc, 2.0, 1.0)      # disc slices oversampled x2 vs. empty ones
    model = build_uni_model(cfg, device)
    log.info(f"parameters: {count_params(model) / 1e6:.2f} M")
    last_path, best_path = out / "last.pt", out / "best.pt"
    resume = last_path.exists()
    if not resume and cfg.train.init_from:
        load_init(model, cfg.train.init_from, log)
    groups, frozen = stage_groups(model, cfg, stage)
    set_frozen(model, frozen)
    frozen_bb = model.backbone in frozen
    weighting = UniWeighting(cfg.loss).to(device)
    optim = MultiOptim(groups + ([{"params": list(weighting.parameters()), "kind": "adamw", "lr": float(cfg.train.lr)}]
                                 if list(weighting.parameters()) else []), cfg)
    scaler = (torch.amp.GradScaler("cuda", enabled=use_scaler) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_scaler))
    epochs, val_every = int(cfg.train.epochs), int(cfg.train.val_every)
    stopper = EarlyStopper(max(int(np.ceil(int(cfg.train.patience) / val_every)), 1))
    pos_weight = pos_weight_for(cfg).to(device) if model.use_cls else None
    history: List[dict] = []
    start = 0
    if resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        weighting.load_state_dict(ck["weighting"])
        scaler.load_state_dict(ck["scaler"])
        stopper.best, stopper.bad, history, start = ck["best"], ck["bad"], ck["history"], ck["epoch"] + 1
        log.info(f"resumed from {last_path} at epoch {start}")
    text = getattr(model, "text", None)
    if (text is not None and text.requested == "t5" and not text.uses_t5
            and not bool(cfg.to_dict().get("text", {}).get("allow_fallback", False))):
        # a silent fallback would make the main run identical to the uni_notext ablation
        raise RuntimeError("text.encoder=t5 but the T5 cache could not be loaded. Run tools/fetch_text_model.py on the "
                           "login node, or set text.allow_fallback=true / text.encoder=learned explicitly.")
    val_loader = DataLoader(val_ds, bs, shuffle=False, num_workers=nw)
    monitor = cfg.train.monitor
    tasks = [TASK_DET] if stage == 2 else [TASK_DET, TASK_GRADE]
    n_it = int(cfg.train.iters_per_epoch)
    for epoch in range(start, epochs):
        if stopper.should_stop:
            log.info("early stopping")
            break
        t0 = time.time()
        gen = torch.Generator().manual_seed(int(cfg.seed) + epoch)
        sampler = WeightedRandomSampler(torch.as_tensor(weights), n_it * bs, replacement=True, generator=gen)
        loader = DataLoader(train_ds, bs, sampler=sampler, num_workers=nw, drop_last=False)
        model.train()
        for m in frozen:
            m.eval()
        sums: Dict[str, float] = {}
        for it, batch in enumerate(loader):
            optim.set_factor(lr_for(cfg, epoch + (it + 1) / n_it, epochs))
            batch = to_device(batch, device)
            task = tasks[int(torch.randint(len(tasks), (1,), generator=gen))]
            with amp_ctx:
                losses = batch_losses(model, batch, cfg, stage, task, pos_weight, frozen_bb)
            if all(v is None for v in losses.values()):
                continue
            total, logs = weighting(losses)
            optim.zero_grad()
            scaler.scale(total).backward()
            for o in optim.opts.values():
                scaler.unscale_(o)
            torch.nn.utils.clip_grad_norm_(optim.params(), float(cfg.train.grad_clip))
            for o in optim.opts.values():
                scaler.step(o)
            scaler.update()
            logs["loss_total"] = float(total.detach())
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v
        row = {"epoch": epoch + 1, **{k: v / n_it for k, v in sums.items()}}
        do_val = (epoch + 1) % val_every == 0 or epoch + 1 == epochs
        improved = False
        if do_val:
            with amp_ctx:
                row.update(validate(model, val_loader, cfg, device, amp_ctx, stage, pos_weight))
            score = float(row[monitor])
            improved = stopper.update(score)
            ckpt = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch + 1, "score": score, "stage": stage}
            if improved:
                atomic_save(ckpt, best_path)
        row["time_s"] = time.time() - t0
        history.append(row)
        atomic_save({"model": model.state_dict(), "config": cfg.to_dict(), "optim": optim.state_dict(),
                    "weighting": weighting.state_dict(), "scaler": scaler.state_dict(), "best": stopper.best,
                    "bad": stopper.bad, "history": history, "epoch": epoch, "stage": stage}, last_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log.info(f"epoch {epoch + 1}/{epochs} loss={row.get('loss_total', float('nan')):.4f} "
                 f"{monitor}={row.get(monitor, float('nan')):.4f}{' *' if improved else ''} ({row['time_s']:.0f}s)")
    if not best_path.exists():
        atomic_save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 0, "score": float("nan"),
                    "stage": stage}, best_path)
    (out / "DONE").write_text("done\n")
    log.info(f"finished: best {monitor}={stopper.best:.4f}")
    return {"best_score": stopper.best, "out_dir": str(out)}


def run_uni_stage(cfg: Config) -> Dict[str, object]:
    """Dispatch on cfg.train.stage: 1,2,3,5 -> this module; 4 and 6 -> cached-embedding stages."""
    if int(cfg.train.stage) in (4, 6):
        from .uni_cached import train_cached
        return train_cached(cfg)
    return train_stage(cfg)
