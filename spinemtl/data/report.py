"""Templated structured reports: build / parse / tokenise.

SPIDER has no free-text radiology reports. Reports are therefore GENERATED FROM A TEMPLATE of the per-disc gradings
(structured reporting), not free text. `fields` is `{disc k: {"pfirrmann": 1..5, <pathology name>: 0/1, ...}}`;
unknown values are simply absent from the dict (and from the text).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from .labels import PATH_NAMES

Fields = Dict[int, Dict[str, int]]

# (positive phrase, negative phrase) per pathology, in the fixed output order (= labels.PATH_NAMES order).
PHRASES = {
    "modic": ("Modic change.", "No Modic change."),
    "up_endplate": ("Upper endplate change.", "No upper endplate change."),
    "low_endplate": ("Lower endplate change.", "No lower endplate change."),
    "spondylolisthesis": ("Spondylolisthesis.", "No spondylolisthesis."),
    "herniation": ("Disc herniation.", "No herniation."),
    "narrowing": ("Disc narrowing.", "No disc narrowing."),
    "bulging": ("Disc bulging.", "No disc bulging."),
}
_SENTENCE_TO_FIELD = {text: (name, 1 - i) for name, pair in PHRASES.items() for i, text in enumerate(pair)}
FIELD_NAMES = ["pfirrmann"] + list(PATH_NAMES)

# ----------------------------------------------------------------------------- vocabulary
SPECIALS = ["<pad>", "<bos>", "<eos>", "<sep>"]
_TOKEN_RE = re.compile(r"[0-9]|[:.]|[A-Za-z]+")


def _template_words() -> List[str]:
    words = {"Disc", "Pfirrmann", "grade"}
    for pos, neg in PHRASES.values():
        for phrase in (pos, neg):
            words.update(w for w in _TOKEN_RE.findall(phrase) if w not in ".:")
    return sorted(words)


# Deterministic constant: specials, ":" ".", digits 1-9, then the template words in sorted order.
VOCAB: List[str] = SPECIALS + [":", "."] + [str(i) for i in range(1, 10)] + _template_words()
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}
PAD_ID, BOS_ID, EOS_ID, SEP_ID = (TOKEN_TO_ID[t] for t in SPECIALS)


# ----------------------------------------------------------------------------- build / parse
def build_report(fields: Fields) -> str:
    """Template text for `fields`, discs in ascending k. Discs without any known value are omitted."""
    blocks = []
    for k in sorted(fields):
        f, parts = fields[k], []
        if "pfirrmann" in f:
            parts.append(f"Pfirrmann grade {int(f['pfirrmann'])}.")
        for name in PATH_NAMES:
            if name in f:
                parts.append(PHRASES[name][0 if int(f[name]) == 1 else 1])
        if parts:
            blocks.append(f"Disc {int(k)}: " + " ".join(parts))
    return " ".join(blocks)


def parse_report(text: str) -> Fields:
    """Inverse of `build_report`; tolerant to unknown / malformed sentences (ignored)."""
    out: Fields = {}
    for block in re.split(r"(?=Disc \d+:)", text):
        m = re.match(r"\s*Disc (\d+):\s*(.*)", block, flags=re.S)
        if not m:
            continue
        fields: Dict[str, int] = {}
        for raw in m.group(2).split("."):
            sent = raw.strip()
            if not sent:
                continue
            pf = re.fullmatch(r"Pfirrmann grade ([1-5])", sent)
            if pf:
                fields["pfirrmann"] = int(pf.group(1))
            elif sent + "." in _SENTENCE_TO_FIELD:
                name, val = _SENTENCE_TO_FIELD[sent + "."]
                fields[name] = val
        out[int(m.group(1))] = fields
    return out


def fields_from_labels(ks: Sequence[int], path: Sequence[Sequence[float]], pfirr: Sequence[int]) -> Fields:
    """Fields from per-disc label arrays (path < 0 / pfirr <= 0 = unknown -> omitted)."""
    out: Fields = {}
    for k, p, g in zip(ks, path, pfirr):
        f: Dict[str, int] = {}
        if int(g) > 0:
            f["pfirrmann"] = int(g)
        for j, name in enumerate(PATH_NAMES):
            if float(p[j]) >= 0:
                f[name] = int(float(p[j]) > 0.5)
        if f:
            out[int(k)] = f
    return out


# ----------------------------------------------------------------------------- tokens
def tokenize(text: str) -> List[str]:
    """Word-level tokens; a <sep> is inserted between disc blocks."""
    toks: List[str] = []
    for w in _TOKEN_RE.findall(text):
        if w == "Disc" and toks:
            toks.append("<sep>")
        toks.append(w)
    return toks


def encode(text: str, max_len: Optional[int] = None) -> List[int]:
    """<bos> tokens <eos>; unknown words raise KeyError (the template vocabulary is closed)."""
    ids = [BOS_ID] + [TOKEN_TO_ID[t] for t in tokenize(text)] + [EOS_ID]
    if max_len is not None and len(ids) > max_len:
        ids = ids[:max_len - 1] + [EOS_ID]
    return ids


def decode(ids: Sequence[int]) -> str:
    """Token ids -> text (stops at <eos>, skips specials)."""
    words: List[str] = []
    for i in ids:
        i = int(i)
        if i == EOS_ID:
            break
        if i in (PAD_ID, BOS_ID, SEP_ID):
            continue
        words.append(VOCAB[i])
    return " ".join(words).replace(" :", ":").replace(" .", ".")


# ----------------------------------------------------------------------------- metrics on fields
def field_accuracy(refs: Sequence[Fields], hyps: Sequence[Fields]) -> Dict[str, float]:
    """Per-field accuracy over the reference's (disc, field) entries; a missing hypothesis disc/field is wrong.

    Returns acc_<field> for the 8 fields, `field_acc_macro` (mean over fields that occur) and `exact_match`
    (fraction of series whose parsed fields are identical).
    """
    hit = {n: 0 for n in FIELD_NAMES}
    tot = {n: 0 for n in FIELD_NAMES}
    exact = 0
    for ref, hyp in zip(refs, hyps):
        exact += int(ref == hyp)
        for k, f in ref.items():
            for name, val in f.items():
                tot[name] += 1
                hit[name] += int(hyp.get(k, {}).get(name) == val)
    out = {f"acc_{n}": (hit[n] / tot[n] if tot[n] else float("nan")) for n in FIELD_NAMES}
    vals = [out[f"acc_{n}"] for n in FIELD_NAMES if tot[n]]
    out["field_acc_macro"] = float(sum(vals) / len(vals)) if vals else 0.0
    out["exact_match"] = exact / len(refs) if refs else 0.0
    return out
