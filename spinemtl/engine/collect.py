"""Collect eval dirs into result tables: CSVs with bootstrap CIs, Holm-corrected significance, LaTeX (booktabs)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..data.labels import PATH_NAMES
from ..data.report import field_accuracy, parse_report
from . import calibration as CAL
from . import metrics as M
from . import stats as S
from . import topsis as T

NAN = float("nan")
REPEAT_RE = re.compile(r"^(?P<base>.+?)__(?P<kind>seed|fold)(?P<idx>\d+)$")


# ----------------------------------------------------------------------------- discovery / loading
def discover(runs: Path) -> Dict[str, Path]:
    """name -> eval dir. SpineUni: runs/<n>_uni6/eval_t2 (or _uni1 for single-task controls / baselines),
    SpineMTNet: runs/<n>_s4/eval_t2 (named 'mtnet_<n>'), single-task baseline: runs/baseline_seg_only/eval_t2."""
    found: Dict[str, Path] = {}
    for d in sorted(runs.glob("*_uni1/eval_t2")):
        found[d.parent.name[:-5]] = d
    for d in sorted(runs.glob("*_uni6/eval_t2")):
        found[d.parent.name[:-5]] = d
    for d in sorted(runs.glob("*_s4/eval_t2")):
        found[f"mtnet_{d.parent.name[:-3]}"] = d
    for d in sorted(runs.glob("baseline_seg_only*/eval_t2")):
        found[d.parent.name] = d
    return found


def _read(path: Path, kind: str):
    if not path.exists():
        return None
    return json.load(open(path)) if kind == "json" else pd.read_csv(path)


def load_entry(d: Path) -> Dict[str, object]:
    """All result files of one eval dir (missing files -> None)."""
    return {"summary": _read(d / "test_summary.json", "json"), "series": _read(d / "test_segmentation_per_series.csv", "csv"),
            "per_disc": _read(d / "test_segmentation_per_disc.csv", "csv"),
            "oracle": _read(d / "test_discs_oracle.csv", "csv"), "val_oracle": _read(d / "val_discs_oracle.csv", "csv"),
            "reports": _read(d / "test_reports.json", "json"), "eff": _read(d / "efficiency.json", "json"),
            "rob": _read(d / "robustness.json", "json")}


def _g(d: Optional[dict], *keys, default=NAN):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def point_metrics(e: Dict[str, object]) -> Dict[str, float]:
    """Point estimates from test_summary.json (classification / report from the ORACLE-region setting)."""
    s = e["summary"] or {}
    seg, det = s.get("segmentation", {}), s.get("detection", {})
    co, rep = s.get("clinical_oracle", {}), s.get("report_oracle", {})
    return {"dice": seg.get("dice_ivd_mean", NAN), "hd95": seg.get("hd95_ivd_mean", NAN), "assd": seg.get("assd_ivd_mean", NAN),
            "inst_dice": seg.get("ivd_instance_dice_mean", NAN), "detection_rate": seg.get("detection_rate_mean", NAN),
            "ap50_disc": det.get("ap50_disc", NAN), "ap50_95_disc": det.get("ap50_95_disc", NAN),
            "map50": det.get("map50", NAN), "map50_95": det.get("map50_95", NAN),
            "disc_det_3d": det.get("disc_detection_rate_3d", NAN),
            "mean_auroc": co.get("mean_auroc", NAN), "pfirrmann_qwk": co.get("pfirrmann_qwk", NAN),
            "pfirrmann_acc": co.get("pfirrmann_acc", NAN), "pfirrmann_mae": co.get("pfirrmann_mae", NAN),
            "level_acc": co.get("level_acc", NAN), "report_field_acc": rep.get("field_acc_macro", NAN),
            "report_exact": rep.get("exact_match", NAN), "bleu4": rep.get("bleu4", NAN), "rouge_l": rep.get("rouge_l", NAN)}


# ----------------------------------------------------------------------------- CIs
def _disc_arrays(df: pd.DataFrame) -> List[np.ndarray]:
    """Per-patient arrays [p_(7), y_(7), pfirr_pred, pfirr_true, level_pred, level_true] for grouped bootstrap."""
    cols = [f"p_{n}" for n in PATH_NAMES] + [f"y_{n}" for n in PATH_NAMES] + ["pfirr_pred", "pfirr_true", "level_pred", "level_true"]
    return [g[cols].values.astype(float) for _, g in df.groupby("patient_id")]


def _clin_stat(name: str) -> Callable[[List[np.ndarray]], float]:
    def f(arrs: List[np.ndarray]) -> float:
        a = np.concatenate(arrs)
        if name == "mean_auroc":
            v = [M.binary_auroc(a[a[:, 7 + j] >= 0, 7 + j].astype(int), a[a[:, 7 + j] >= 0, j]) for j in range(7)]
            return M.nanmean(v)
        if name == "pfirrmann_qwk":
            ok = a[:, 15] > 0
            return M.safe_qwk(a[ok, 15].astype(int), a[ok, 14].astype(int)) if ok.any() else NAN
        ok = a[:, 17] >= 0
        return float((a[ok, 16] == a[ok, 17]).mean()) if ok.any() else NAN
    return f


def confidence_intervals(e: Dict[str, object], n_boot: int) -> Dict[str, Tuple[float, float]]:
    """Patient-level bootstrap 95% CIs of the headline metrics from the per-series / per-disc / report files."""
    ci: Dict[str, Tuple[float, float]] = {}
    ser = e["series"]
    if ser is not None:
        for col, name in (("dice_ivd", "dice"), ("hd95_ivd", "hd95"), ("assd_ivd", "assd"), ("ivd_instance_dice", "inst_dice"),
                          ("ap50_disc", "ap50_disc")):
            if col in ser:
                ci[name] = S.bootstrap_ci(ser[col].values, n_boot)
    orc = e["oracle"]
    if orc is not None and len(orc) and "patient_id" in orc:
        arrs = _disc_arrays(orc)
        for name in ("mean_auroc", "pfirrmann_qwk", "level_acc"):
            ci[name] = S.grouped_bootstrap_ci(arrs, _clin_stat(name), n_boot)
    rep = e["reports"]
    if rep:
        per = [field_accuracy([{int(k): v for k, v in r["ref_fields"].items()}],
                              [parse_report(r["oracle"])])["field_acc_macro"]
               for r in rep]
        ci["report_field_acc"] = S.bootstrap_ci(per, n_boot)
    return ci


# ----------------------------------------------------------------------------- significance
def compare(ref: Dict[str, object], other: Dict[str, object]) -> Dict[str, float]:
    """Raw p-values / effect sizes of `other` vs `ref` (paired on series / on (series, disc))."""
    out: Dict[str, float] = {}
    if ref["series"] is not None and other["series"] is not None:
        a, b = ref["series"].set_index("series_id"), other["series"].set_index("series_id")
        idx = a.index.intersection(b.index)
        for col, name in (("dice_ivd", "dice"), ("hd95_ivd", "hd95")):
            if len(idx) and col in a and col in b:
                x, y = b.loc[idx, col].values, a.loc[idx, col].values        # other minus ref
                out[f"p_{name}"] = S.paired_wilcoxon(x, y)
                d = S.mean_diff_ci(x, y)
                out[f"diff_{name}"], out[f"diff_{name}_lo"], out[f"diff_{name}_hi"] = d["mean_diff"], d["ci_low"], d["ci_high"]
        if len(idx):
            out["cliffs_dice"] = S.cliffs_delta(b.loc[idx, "dice_ivd"].values, a.loc[idx, "dice_ivd"].values)
    ro, oo = ref["oracle"], other["oracle"]
    if ro is not None and oo is not None and len(ro) and len(oo):
        m = ro.merge(oo, on=["series_id", "disc"], suffixes=("_r", "_o"))
        ps = []
        for n in PATH_NAMES:
            ok = m[f"y_{n}_r"] >= 0
            if ok.sum() > 1 and m.loc[ok, f"y_{n}_r"].nunique() == 2:
                ps.append(S.delong_test(m.loc[ok, f"y_{n}_r"].astype(int), m.loc[ok, f"p_{n}_o"], m.loc[ok, f"p_{n}_r"])["p"])
        ps = [p for p in ps if np.isfinite(p)]
        if ps:
            out["p_auroc"] = float(S.holm_bonferroni(ps).min())            # Holm across the pathology labels
        ok = m["pfirr_true_r"] > 0
        if ok.any():
            out["p_pfirr_mcnemar"] = S.mcnemar(m.loc[ok, "pfirr_pred_o"] == m.loc[ok, "pfirr_true_r"],
                                               m.loc[ok, "pfirr_pred_r"] == m.loc[ok, "pfirr_true_r"])
    return out


def significance_table(entries: Dict[str, Dict[str, object]], ref_name: str) -> pd.DataFrame:
    """One row per compared model; p-values Holm-corrected across the compared models for each metric."""
    rows = [dict(model=n, **compare(entries[ref_name], e)) for n, e in entries.items() if n != ref_name]
    df = pd.DataFrame(rows)
    for col in [c for c in df.columns if c.startswith("p_")]:
        ok = df[col].notna()
        df.loc[ok, col + "_holm"] = S.holm_bonferroni(df.loc[ok, col].values)
    return df


# ----------------------------------------------------------------------------- repeats (seeds / folds)
def repeat_summary(table: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """mean +- s.d. (ddof=1) over runs named <base>__seedS / <base>__foldK, per base."""
    rows = []
    t = table.copy()
    m = t["model"].map(lambda s: REPEAT_RE.match(s))
    t["base"], t["kind"] = m.map(lambda x: x.group("base") if x else None), m.map(lambda x: x.group("kind") if x else None)
    for (base, kind), g in t.dropna(subset=["base"]).groupby(["base", "kind"]):
        row = {"model": base, "kind": kind, "n_runs": len(g)}
        for c in cols:
            row[f"{c}_mean"], row[f"{c}_sd"] = float(g[c].mean()), float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- subgroups
def subgroup_table(entries: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    """Mean Dice by manufacturer, field strength and (per-disc) Pfirrmann grade."""
    rows = []
    for n, e in entries.items():
        ser, pdisc = e["series"], e["per_disc"]
        if ser is not None:
            for col, label in (("manufacturer", "manufacturer"), ("field_strength", "field_strength")):
                if col in ser:
                    for val, g in ser.groupby(col):
                        rows.append({"model": n, "group": label, "value": val, "n": len(g), "dice": float(g["dice_ivd"].mean())})
        if pdisc is not None and "pfirrmann" in pdisc:
            for val, g in pdisc[pdisc["pfirrmann"] > 0].groupby("pfirrmann"):
                rows.append({"model": n, "group": "pfirrmann", "value": val, "n": len(g), "dice": float(g["dice"].mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- LaTeX
def tex_escape(s: object) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def fmt(v: float, nd: int = 3, ci: Optional[Tuple[float, float]] = None, mark: str = "") -> str:
    if v is None or not np.isfinite(v):
        return "--"
    s = f"{v:.{nd}f}" + (f"$^{{{mark}}}$" if mark else "")
    if ci is not None and all(np.isfinite(ci)):
        s += f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def booktabs(header: Sequence[str], rows: Sequence[Sequence[str]], caption: str, label: str, note: str = "") -> str:
    """LaTeX table (booktabs), first column left-aligned, the rest right-aligned."""
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
             "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines.append(f"\\par\\smallskip{{\\footnotesize {note}}}")
    return "\n".join(lines + ["\\end{table}"]) + "\n"


def _mark(sig: pd.DataFrame, model: str, col: str) -> str:
    if sig is None or sig.empty or col + "_holm" not in sig:
        return ""
    r = sig[sig["model"] == model]
    return S.significance_marker(float(r[col + "_holm"].iloc[0])) if len(r) and np.isfinite(r[col + "_holm"].iloc[0]) else ""


def write_tables(table: pd.DataFrame, cis: Dict[str, dict], sig: pd.DataFrame, entries, out: Path, ref: str,
                 calib: Optional[pd.DataFrame], rep: pd.DataFrame, subgroups: pd.DataFrame) -> List[str]:
    """Write all LaTeX tables; returns the file names written."""
    note = (f"Mean [95\\% patient-level bootstrap CI, 2000 resamples]. Significance vs. {tex_escape(ref)} "
            "(paired Wilcoxon, Holm-corrected): $^{*}$ p<0.05, $^{**}$ p<0.01, $^{***}$ p<0.001.")
    written: List[str] = []

    def cell(n, c, nd=3, sigcol=None):
        r = table.loc[table["model"] == n, c]
        return fmt(float(r.iloc[0]) if len(r) else NAN, nd, cis.get(n, {}).get(c), _mark(sig, n, sigcol) if sigcol else "")

    def emit(fname, header, cols, caption, label, names=None, extra_note=""):
        names = names or list(table["model"])
        rows = [[tex_escape(n)] + [cell(n, c, nd, s) for c, nd, s in cols] for n in names]
        (out / fname).write_text(booktabs(header, rows, caption, label, note + extra_note))
        written.append(fname)

    names_main = [n for n in table["model"] if not REPEAT_RE.match(n)]
    emit("tab_main_segmentation.tex", ["Model", "Dice", "HD95 (mm)", "ASSD (mm)", "Inst. Dice"],
         [("dice", 3, "p_dice"), ("hd95", 2, "p_hd95"), ("assd", 2, None), ("inst_dice", 3, None)],
         "Disc segmentation on the test split.", "tab:seg", names_main)
    emit("tab_detection.tex", ["Model", "AP$_{50}$ disc", "AP$_{50:95}$ disc", "mAP$_{50}$", "mAP$_{50:95}$", "3D det. rate"],
         [("ap50_disc", 3, None), ("ap50_95_disc", 3, None), ("map50", 3, None), ("map50_95", 3, None), ("disc_det_3d", 3, None)],
         "Per-slice detection (COCO-style AP, implemented in-house).", "tab:det", names_main)
    emit("tab_classification.tex", ["Model", "Mean AUROC", "Pfirrmann QWK", "Pfirrmann acc.", "Level acc."],
         [("mean_auroc", 3, "p_auroc"), ("pfirrmann_qwk", 3, "p_pfirr_mcnemar"), ("pfirrmann_acc", 3, None), ("level_acc", 3, None)],
         "Disc-level classification (oracle regions, MIL aggregation). AUROC marker: DeLong; QWK marker: McNemar on Pfirrmann.",
         "tab:cls", names_main)
    emit("tab_report.tex", ["Model", "Field acc.", "Exact match", "BLEU-4", "ROUGE-L"],
         [("report_field_acc", 3, None), ("report_exact", 3, None), ("bleu4", 3, None), ("rouge_l", 3, None)],
         "Templated structured reports (generated from the gradings; not free text).", "tab:rep", names_main)
    abl = table.copy()
    ref_row = abl[abl["model"] == ref]
    names_abl = [n for n in names_main]
    rows = []
    for n in names_abl:
        d = (float(abl.loc[abl["model"] == n, "dice"].iloc[0]) - float(ref_row["dice"].iloc[0])) if len(ref_row) else NAN
        rows.append([tex_escape(n), cell(n, "dice", 3, "p_dice"), cell(n, "hd95", 2, "p_hd95"), cell(n, "ap50_disc"),
                     cell(n, "mean_auroc"), cell(n, "pfirrmann_qwk"), cell(n, "level_acc"), cell(n, "report_field_acc"),
                     fmt(d, 3) if n != ref else "--"])
    (out / "tab_ablation_spineuni.tex").write_text(booktabs(
        ["Variant", "Dice", "HD95", "AP$_{50}$", "AUROC", "QWK", "Level", "Rep. acc.", "$\\Delta$Dice"], rows,
        "SpineUni ablations (rows) with differences to the full model.", "tab:ablation", note))
    written.append("tab_ablation_spineuni.tex")
    if not rep.empty:
        cols = [c[:-5] for c in rep.columns if c.endswith("_mean") and c[:-5] in ("dice", "hd95", "ap50_disc", "mean_auroc", "pfirrmann_qwk", "report_field_acc")]
        rows = [[tex_escape(f"{r['model']} ({r['kind']}, n={int(r['n_runs'])})")] +
                [f"{r[c + '_mean']:.3f} $\\pm$ {r[c + '_sd']:.3f}" if np.isfinite(r[c + "_mean"]) else "--" for c in cols] for _, r in rep.iterrows()]
        (out / "tab_cv_seed.tex").write_text(booktabs(["Model"] + [tex_escape(c) for c in cols], rows,
                                                      "Mean $\\pm$ s.d. over folds / seeds.", "tab:cv", ""))
        written.append("tab_cv_seed.tex")
    eff = [(n, e["eff"]) for n, e in entries.items() if e["eff"]]
    if eff:
        rows = [[tex_escape(n), f"{x['params']['total'] / 1e6:.2f}", f"{x['gmacs']:.1f}", f"{x['latency_ms_per_slice']:.1f}",
                 f"{x['latency_s_per_series']:.2f}", "--" if x.get("peak_gpu_memory_mb") is None else f"{x['peak_gpu_memory_mb']:.0f}"]
                for n, x in eff]
        (out / "tab_efficiency.tex").write_text(booktabs(["Model", "Params (M)", "GMACs", "ms/slice", "s/series", "Peak mem (MB)"], rows,
                                                         "Efficiency at the configured input size.", "tab:eff"))
        written.append("tab_efficiency.tex")
    rob = [(n, e["rob"]) for n, e in entries.items() if e["rob"]]
    if rob:
        keys = list(rob[0][1])
        rows = [[tex_escape(n)] + [fmt(x[k]["dice_mean"]) if k in x else "--" for k in keys] for n, x in rob]
        (out / "tab_robustness.tex").write_text(booktabs(["Model"] + [tex_escape(k) for k in keys], rows,
                                                         "Dice under synthetic test-time corruptions.", "tab:rob"))
        written.append("tab_robustness.tex")
    if calib is not None and not calib.empty:
        g = calib.groupby("model")[["ece", "ece_scaled", "brier", "brier_scaled"]].mean().reset_index()
        rows = [[tex_escape(r["model"])] + [f"{r[c]:.4f}" for c in ("ece", "ece_scaled", "brier", "brier_scaled")] for _, r in g.iterrows()]
        (out / "tab_calibration.tex").write_text(booktabs(["Model", "ECE", "ECE (T-scaled)", "Brier", "Brier (T-scaled)"], rows,
                                                          "Calibration averaged over the pathology labels; temperature fitted on validation.", "tab:cal"))
        written.append("tab_calibration.tex")
    if not subgroups.empty:
        g = subgroups[subgroups["model"] == ref] if (subgroups["model"] == ref).any() else subgroups
        rows = [[tex_escape(f"{r['group']}={r['value']}"), str(int(r["n"])), f"{r['dice']:.3f}"] for _, r in g.iterrows()]
        (out / "tab_subgroups.tex").write_text(booktabs(["Subgroup", "n", "Dice"], rows, f"Dice by subgroup ({tex_escape(ref)}).", "tab:sub"))
        written.append("tab_subgroups.tex")
    return written


# ----------------------------------------------------------------------------- driver
def collect(runs: Path, out: Path, ref: str = "uni", n_boot: int = 2000, topsis: bool = True) -> Dict[str, object]:
    """Scan `runs`, write results/*.csv and *.tex. Returns a summary dict (models, files)."""
    out.mkdir(parents=True, exist_ok=True)
    dirs = discover(runs)
    entries = {n: load_entry(d) for n, d in dirs.items()}
    entries = {n: e for n, e in entries.items() if e["summary"] is not None}
    if not entries:
        raise SystemExit(f"no eval directories found below {runs}")
    ref = ref if ref in entries else next(iter(entries))
    cis = {n: confidence_intervals(e, n_boot) for n, e in entries.items()}
    rows = []
    for n, e in entries.items():
        row = {"model": n, **point_metrics(e)}
        for k, (lo, hi) in cis[n].items():
            row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = lo, hi
        rows.append(row)
    table = pd.DataFrame(rows)
    sig = significance_table(entries, ref) if len(entries) > 1 else pd.DataFrame()
    if not sig.empty:
        sig.to_csv(out / "significance.csv", index=False)
        table = table.merge(sig, on="model", how="left")
        table["dice_delta_vs_ref"] = table["model"].map(lambda n: table.loc[table["model"] == n, "dice"].iloc[0] - table.loc[table["model"] == ref, "dice"].iloc[0])
    table.to_csv(out / "ablation_table.csv", index=False)
    metric_cols = [c for c in ("dice", "hd95", "ap50_disc", "mean_auroc", "pfirrmann_qwk", "level_acc", "report_field_acc") if c in table]
    rep = repeat_summary(table, metric_cols)
    if not rep.empty:
        rep.to_csv(out / "cv_seed_summary.csv", index=False)
    sub = subgroup_table(entries)
    sub.to_csv(out / "subgroups.csv", index=False)
    cal_rows = []
    for n, e in entries.items():
        if e["oracle"] is not None and e["val_oracle"] is not None and len(e["oracle"]) and len(e["val_oracle"]):
            c = CAL.calibration_table(e["val_oracle"], e["oracle"], PATH_NAMES)
            c.insert(0, "model", n)
            cal_rows.append(c)
            rel = out / "reliability"
            rel.mkdir(exist_ok=True)
            for nm in PATH_NAMES:
                m = e["oracle"][f"y_{nm}"] >= 0
                CAL.reliability_bins(e["oracle"].loc[m, f"p_{nm}"], e["oracle"].loc[m, f"y_{nm}"]).to_csv(rel / f"{n}_{nm}.csv", index=False)
    calib = pd.concat(cal_rows) if cal_rows else None
    if calib is not None:
        calib.to_csv(out / "calibration.csv", index=False)
    eff = [{"model": n, **{k: v for k, v in e["eff"].items() if not isinstance(v, dict)}, **{f"params_{k}": v for k, v in e["eff"]["params"].items()}}
           for n, e in entries.items() if e["eff"]]
    if eff:
        pd.DataFrame(eff).to_csv(out / "efficiency.csv", index=False)
    written = write_tables(table, cis, sig, entries, out, ref, calib, rep, sub)
    if topsis and len(table) >= 2:
        sub_t = table[~table["model"].map(lambda s: bool(REPEAT_RE.match(s)))]
        used, _ = T.select_criteria(sub_t)
        if len(used) >= 2 and len(sub_t) >= 2:
            w = T.parse_weights(None, used)
            tab = T.rank_table(sub_t, "model", used, w)
            tab.to_csv(out / "topsis_ranking.csv", index=False)
            (out / "tab_topsis.tex").write_text(T.latex_table(tab, "model"))
            T.sensitivity(sub_t, "model", used, w).to_csv(out / "topsis_sensitivity.csv", index=False)
            written.append("tab_topsis.tex")
    return {"models": list(entries), "reference": ref, "tables": written}
