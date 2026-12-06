#!/usr/bin/env python3
"""Paper figures (matplotlib; PDF + PNG into results/figures/).

File-based figures (need only runs/ outputs): curves, confusion, reliability, boxplots, reports.
Model-based figures (need --ckpt of a SpineUni model, run on CPU/GPU): qualitative, detection, queries, mil, saliency.
  qualitative: T2 | GT | each --baseline ckpt | SpineUni for the best / median / worst test series by Dice.
  queries:     per-query masks of the last decoder layer = the masks that gate masked attention in the next layer
               (the attention probabilities themselves are not exposed by the fused SDPA kernel).
  saliency:    Grad-CAM-style map of a pathology logit of a disc query w.r.t. the d1 feature map.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FILE_FIGS = ["curves", "confusion", "reliability", "boxplots", "reports"]
MODEL_FIGS = ["qualitative", "detection", "queries", "mil", "saliency"]


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def fig_curves(runs: Path, name: str, out: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    hist = sorted(runs.glob(f"{name}_uni[1-6]/history*.csv"))
    if not hist:
        return
    fig, axes = plt.subplots(1, len(hist), figsize=(3.2 * len(hist), 2.8), squeeze=False)
    for ax, h in zip(axes[0], hist):
        df = pd.read_csv(h)
        for c in [c for c in df.columns if c not in ("epoch", "time_s", "lr") and df[c].notna().any()][:5]:
            ax.plot(df["epoch"] if "epoch" in df else range(len(df)), df[c], label=c)
        ax.set_title(f"{h.parent.name[len(name) + 1:]}/{h.stem}", fontsize=8)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=5)
    save(fig, out, "training_curves")


def fig_confusion(evald: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    df = pd.read_csv(evald / "test_discs_oracle.csv")
    df = df[df["pfirr_true"] > 0]
    cm = np.zeros((5, 5), int)
    for t, p in zip(df["pfirr_true"], df["pfirr_pred"]):
        cm[int(t) - 1, int(np.clip(p, 1, 5)) - 1] += 1
    fig, ax = plt.subplots(figsize=(3.2, 3))
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks(range(5), range(1, 6))
    ax.set_xlabel("predicted grade")
    ax.set_ylabel("reference grade")
    save(fig, out, "pfirrmann_confusion")


def fig_reliability(evald: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from spinemtl.data.labels import PATH_NAMES
    from spinemtl.engine.calibration import reliability_bins
    df = pd.read_csv(evald / "test_discs_oracle.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for n in PATH_NAMES:
        m = df[f"y_{n}"] >= 0
        t = reliability_bins(df.loc[m, f"p_{n}"], df.loc[m, f"y_{n}"], 8).dropna()
        ax.plot(t["mean_conf"], t["frac_pos"], marker="o", ms=3, lw=1, label=n)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend(fontsize=5)
    save(fig, out, "reliability")


def fig_boxplots(evald: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(evald / "test_segmentation_per_disc.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    g = df[df["pfirrmann"] > 0]
    axes[0].boxplot([g.loc[g["pfirrmann"] == k, "dice"] for k in sorted(g["pfirrmann"].unique())], tick_labels=sorted(g["pfirrmann"].unique()))
    axes[0].set_xlabel("Pfirrmann grade")
    axes[0].set_ylabel("Dice")
    ks = sorted(df["disc"].unique())
    axes[1].boxplot([df.loc[df["disc"] == k, "dice"] for k in ks], tick_labels=ks)
    axes[1].set_xlabel("disc level k (bottom-up)")
    save(fig, out, "dice_by_grade_and_level")


def fig_reports(evald: Path, out: Path, n: int = 3) -> None:
    import matplotlib.pyplot as plt
    import textwrap
    reps = json.load(open(evald / "test_reports.json"))[:n]
    fig, axes = plt.subplots(len(reps), 2, figsize=(10, 2.6 * len(reps)), squeeze=False)
    for ax_row, r in zip(axes, reps):
        for ax, key, title in zip(ax_row, ("reference", "oracle"), ("Reference (templated from gradings)", "Generated")):
            ax.axis("off")
            ax.set_title(f"{title} - series {r['pid']}", fontsize=8, loc="left")
            ax.text(0, 1, "\n".join(textwrap.wrap(r[key], 70)[:14]), va="top", fontsize=6, family="monospace")
    save(fig, out, "example_reports")


# ----------------------------------------------------------------------------- model-based
def _setup(ckpt: str, sets):
    from spinemtl.engine.trainer import autocast_ctx
    from spinemtl.engine.uni_evaluator import load_uni
    from spinemtl.utils import get_device
    device = get_device("auto")
    model, agg, cfg = load_uni(ckpt, sets, device)
    return model, agg, cfg, device, autocast_ctx(device, False)[0]


def _slice_with_discs(msk):
    import numpy as np
    return int(np.argmax((msk >= 200).reshape(msk.shape[0], -1).sum(1)))


def fig_qualitative(ckpts, evald: Path, out: Path, sets) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from spinemtl.data.dataset import SeriesStore
    df = pd.read_csv(evald / "test_segmentation_per_series.csv").sort_values("dice_ivd")
    picks = {"worst": df.iloc[0], "median": df.iloc[len(df) // 2], "best": df.iloc[-1]}
    models = {n: _setup(p, sets) for n, p in ckpts.items()}
    first = next(iter(models.values()))
    store = SeriesStore(first[2].data.root)
    fig, axes = plt.subplots(3, 2 + len(models), figsize=(2.2 * (2 + len(models)), 6.6), squeeze=False)
    for r, (tag, row) in enumerate(picks.items()):
        pid = int(row["patient_id"])
        img, msk, _ = store.get(pid)
        s = _slice_with_discs(np.asarray(msk))
        axes[r, 0].imshow(np.asarray(img[s, 0], dtype=np.float32), cmap="gray")
        axes[r, 0].set_title(f"{tag}: T2 ({pid})", fontsize=7)
        axes[r, 1].imshow(np.asarray(img[s, 0], dtype=np.float32), cmap="gray")
        axes[r, 1].imshow(np.ma.masked_where(np.asarray(msk[s]) < 200, np.asarray(msk[s]) >= 200), cmap="autumn", alpha=0.6)
        axes[r, 1].set_title("GT", fontsize=7)
        for c, (n, (model, _, cfg, device, amp)) in enumerate(models.items()):
            from spinemtl.engine.uni_evaluator import make_variants, predict_series
            pred = predict_series(model, np.asarray(img), np.asarray(msk).astype(np.int64), {}, pid, cfg, device, amp)
            v = make_variants(pred, model.disc_idx)["dense"][s]
            axes[r, 2 + c].imshow(np.asarray(img[s, 0], dtype=np.float32), cmap="gray")
            axes[r, 2 + c].imshow(np.ma.masked_where(~v, v), cmap="autumn", alpha=0.6)
            axes[r, 2 + c].set_title(n, fontsize=7)
    for a in axes.ravel():
        a.axis("off")
    save(fig, out, "qualitative_best_median_worst")


def _one_slice(ckpt: str, sets, pid: int = None, split: str = "test"):
    import numpy as np
    from spinemtl.data.dataset import SeriesStore, build_input, load_split
    import torch
    model, agg, cfg, device, amp = _setup(ckpt, sets)
    store = SeriesStore(cfg.data.root)
    pid = pid or load_split(cfg, split)[0]
    img, msk, _ = store.get(pid)
    s = _slice_with_discs(np.asarray(msk))
    x = torch.from_numpy(build_input(img, s, cfg.data.channels, int(cfg.data.context)))[None].to(device)
    return model, agg, cfg, device, np.asarray(img[s, 0], dtype=np.float32), np.asarray(msk[s]), x, pid


def fig_detection(ckpt: str, out: Path, sets) -> None:
    import matplotlib.pyplot as plt
    import torch
    from matplotlib.patches import Rectangle
    from spinemtl.models.spineuni.boxes import cxcywh_to_xyxy
    model, _, cfg, device, im, msk, x, pid = _one_slice(ckpt, sets)
    with torch.no_grad():
        last = model.query_forward(model.encode(x), 1)["layers"][-1]
    prob, box = last["logits"][0].softmax(-1), cxcywh_to_xyxy(last["boxes"][0]).cpu()
    h, w = im.shape
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(im, cmap="gray")
    for j in range(prob.shape[0]):
        c = int(prob[j, :3].argmax())
        if float(prob[j, c]) > 0.5:
            b = box[j].numpy() * [w, h, w, h]
            ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=("r", "c", "y")[c], lw=1))
    ax.set_title(f"detections (disc red, vertebra cyan, canal yellow), series {pid}", fontsize=6)
    ax.axis("off")
    save(fig, out, "detection_examples")


def fig_queries(ckpt: str, out: Path, sets) -> None:
    import matplotlib.pyplot as plt
    import torch
    model, _, cfg, device, im, msk, x, pid = _one_slice(ckpt, sets)
    with torch.no_grad():
        last = model.query_forward(model.encode(x), 1)["layers"][-1]
    if last["masks"] is None:
        print("model has no query masks; skipping queries figure")
        return
    prob = last["logits"][0].softmax(-1)
    top = prob[:, :3].max(-1).values.argsort(descending=True)[:8].tolist()
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.2))
    for a, j in zip(axes.ravel(), top):
        a.imshow(im, cmap="gray")
        m = torch.nn.functional.interpolate(last["masks"][:, j:j + 1].float(), size=im.shape, mode="bilinear")[0, 0].sigmoid().cpu()
        a.imshow(m, cmap="jet", alpha=0.5)
        a.set_title(f"q{j} cls={int(prob[j, :3].argmax())} p={float(prob[j, :3].max()):.2f}", fontsize=6)
        a.axis("off")
    save(fig, out, "query_masks")


def fig_mil(ckpt: str, out: Path, sets) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from spinemtl.data.dataset import SeriesStore, load_split
    from spinemtl.data import labels as L
    from spinemtl.engine.uni_evaluator import predict_series
    model, agg, cfg, device, amp = _setup(ckpt, sets)
    if agg is None:
        print("checkpoint has no MIL aggregator; skipping")
        return
    pid = load_split(cfg, "test")[0]
    img, msk, _ = SeriesStore(cfg.data.root).get(pid)
    pred = predict_series(model, np.asarray(img), np.asarray(msk).astype(np.int64), {}, pid, cfg, device, amp)
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for k, embs in sorted(pred["oracle"].items()):
        with torch.no_grad():
            a = agg(torch.stack(embs)[None].to(device))["attn"][0].float().cpu().numpy()
        ax.plot(range(len(a)), a, marker="o", ms=3, label=f"disc {k}")
    ax.set_xlabel("slice index within the disc bag")
    ax.set_ylabel("MIL attention")
    ax.legend(fontsize=6)
    save(fig, out, "mil_slice_attention")


def fig_saliency(ckpt: str, out: Path, sets, label: int = 4) -> None:
    import matplotlib.pyplot as plt
    import torch
    from spinemtl.data.labels import PATH_NAMES
    model, _, cfg, device, im, msk, x, pid = _one_slice(ckpt, sets)
    model.aux_grad_scale = 1.0     # keep the gradient path to the feature map
    bb = model.encode(x)
    feat = bb["feats"]["d1"]
    feat.retain_grad()
    q = model.query_forward(bb, 2)
    prob = q["layers"][-1]["logits"][0].softmax(-1)
    j = int(prob[:, 0].argmax())
    q["grading"]["path"][0, j, label].backward()
    cam = torch.relu((feat.grad.mean((2, 3), keepdim=True) * feat).sum(1))[0].detach().cpu()
    cam = torch.nn.functional.interpolate(cam[None, None], size=im.shape, mode="bilinear")[0, 0]
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(im, cmap="gray")
    ax.imshow(cam / cam.max().clamp(min=1e-8), cmap="jet", alpha=0.45)
    ax.set_title(f"Grad-CAM-style saliency: {PATH_NAMES[label]} (disc query {j})", fontsize=6)
    ax.axis("off")
    save(fig, out, "saliency_pathology")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--name", default="uni", help="SpineUni run name (runs/<name>_uni6/eval_t2)")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--only", nargs="*", default=FILE_FIGS, choices=FILE_FIGS + MODEL_FIGS)
    ap.add_argument("--ckpt", default=None, help="SpineUni checkpoint for model-based figures (default: runs/<name>_uni6/best.pt)")
    ap.add_argument("--baseline", nargs="*", default=[], metavar="NAME=CKPT", help="extra models for the qualitative grid")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    evald = runs / f"{args.name}_uni6" / "eval_t2"
    ckpt = args.ckpt or str(runs / f"{args.name}_uni6" / "best.pt")
    for f in args.only:
        if f == "curves":
            fig_curves(runs, args.name, out)
        elif f == "confusion":
            fig_confusion(evald, out)
        elif f == "reliability":
            fig_reliability(evald, out)
        elif f == "boxplots":
            fig_boxplots(evald, out)
        elif f == "reports":
            fig_reports(evald, out)
        elif f == "qualitative":
            ck = {kv.split("=")[0]: kv.split("=", 1)[1] for kv in args.baseline}
            fig_qualitative({**ck, "SpineUni": ckpt}, evald, out, args.set)
        elif f == "detection":
            fig_detection(ckpt, out, args.set)
        elif f == "queries":
            fig_queries(ckpt, out, args.set)
        elif f == "mil":
            fig_mil(ckpt, out, args.set)
        elif f == "saliency":
            fig_saliency(ckpt, out, args.set)


if __name__ == "__main__":
    main()
