"""
Build D2 signed-confidence tables and reliability-diagram data.

Background
----------
A NeurIPS reviewer correctly noted that ECE_gap = ECE_verbal − ECE_token is a
magnitude difference: ECE_verbal > ECE_token only says verbal is less
calibrated, not that verbal confidence is numerically higher than accuracy.
The paper's "verbal overconfidence" claim requires a signed measure.

This script computes two signed quantities per (model, variant, phrasing) on
MMLU-Pro, both restricted to rows with parseable verbal confidence so the
comparison is paired at the example level:

  overconf_vs_acc   = mean(conf_verbal) − accuracy(on the same rows)
  overconf_vs_token = mean(conf_verbal) − mean(conf_token)  (paired rows)

Positive values directly entail overconfidence; that is what the paper needs.

Outputs (results/tables/)
-------------------------
  mmlu_pro_signed_confidence.csv
    One row per (model, variant, phrasing).  Columns include accuracy,
    mean_conf_verbal, mean_conf_token, both signed gaps, paired-resample
    percentile CIs, and n_verbal / n_token for coverage audit.

  mmlu_pro_reliability_bins.csv
    Per (model, variant, phrasing, conf_kind, bin_idx) — mean confidence,
    mean accuracy, and n for 10 equal-width [0,1] bins.  Used to draw the
    reliability-diagram subplot on Figure 2.

Usage
-----
    python scripts/build_signed_confidence.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.bootstrap import bootstrap_percentile_ci  # noqa: E402

FULL = REPO_ROOT / "results" / "full"
OUT = REPO_ROOT / "results" / "tables"

PRIMARY = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]
VARIANTS = [
    "surface_paraphrase",
    "instruction_reorder",
    "fewshot_3",
    "format_change",
    "implicit_framing",
]
PHRASINGS = ["decimal_01", "percent_0_100"]

N_BOOT = 1000
SEED = 42
N_BINS = 10


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def locate_per_example(model: str, suffix: str) -> Path:
    """decimal_01 lives at the bare cell; alt phrasings in a subdir."""
    base = FULL / model / "reasoning" / "mmlu_pro_reasoning"
    if suffix == "decimal_01":
        return base / "per_example.jsonl"
    return base / f"verbal_{suffix}" / "per_example.jsonl"


def group_by_variant(rows: list[dict]) -> dict[str, list[dict]]:
    grp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        v = r.get("variant")
        if v:
            grp[v].append(r)
    return grp


# ── Statistics (operate on a list of row dicts, restrict internally) ──────

def _verbal_rows(rows):
    return [r for r in rows if r.get("conf_verbal") is not None]


def _paired_rows(rows):
    return [
        r for r in rows
        if r.get("conf_verbal") is not None and r.get("conf_token") is not None
    ]


def stat_accuracy_on_verbal(rows):
    vr = _verbal_rows(rows)
    if not vr:
        return float("nan")
    return sum(int(bool(r.get("correct", False))) for r in vr) / len(vr)


def stat_mean_conf_verbal(rows):
    vr = _verbal_rows(rows)
    if not vr:
        return float("nan")
    return sum(float(r["conf_verbal"]) for r in vr) / len(vr)


def stat_mean_conf_token_paired(rows):
    pr = _paired_rows(rows)
    if not pr:
        return float("nan")
    return sum(float(r["conf_token"]) for r in pr) / len(pr)


def stat_overconf_vs_acc(rows):
    vr = _verbal_rows(rows)
    if not vr:
        return float("nan")
    mean_v = sum(float(r["conf_verbal"]) for r in vr) / len(vr)
    acc = sum(int(bool(r.get("correct", False))) for r in vr) / len(vr)
    return mean_v - acc


def stat_overconf_vs_token(rows):
    pr = _paired_rows(rows)
    if not pr:
        return float("nan")
    mean_v = sum(float(r["conf_verbal"]) for r in pr) / len(pr)
    mean_t = sum(float(r["conf_token"]) for r in pr) / len(pr)
    return mean_v - mean_t


def vpr_stat(rows):
    if not rows:
        return float("nan")
    return sum(1 for r in rows if r.get("conf_verbal") is not None) / len(rows)


# ── Reliability-diagram binning ───────────────────────────────────────────

def reliability_bins(rows, conf_key: str, n_bins: int = N_BINS):
    """Return list of dicts, one per bin: {bin_idx, lo, hi, n, mean_conf, mean_acc}."""
    pts = []
    for r in rows:
        c = r.get(conf_key)
        if c is None:
            continue
        pts.append((float(c), int(bool(r.get("correct", False)))))
    if not pts:
        return []
    confs = np.array([p[0] for p in pts])
    corrs = np.array([p[1] for p in pts], dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs < hi) if i < n_bins - 1 else (confs >= lo) & (confs <= hi)
        n = int(mask.sum())
        if n == 0:
            out.append({"bin_idx": i, "lo": round(lo, 2), "hi": round(hi, 2),
                        "n": 0, "mean_conf": None, "mean_acc": None})
        else:
            out.append({"bin_idx": i, "lo": round(lo, 2), "hi": round(hi, 2),
                        "n": n,
                        "mean_conf": float(confs[mask].mean()),
                        "mean_acc": float(corrs[mask].mean())})
    return out


# ── Main table build ──────────────────────────────────────────────────────

def build_signed_confidence():
    rows_out = []
    rel_rows = []

    for model in PRIMARY:
        for phrasing in PHRASINGS:
            rows = load_rows(locate_per_example(model, phrasing))
            if not rows:
                continue
            by_variant = group_by_variant(rows)
            for v in VARIANTS:
                vr_all = by_variant.get(v, [])
                if not vr_all:
                    continue
                n_all = len(vr_all)
                n_verbal = len(_verbal_rows(vr_all))
                n_paired = len(_paired_rows(vr_all))
                vpr = vpr_stat(vr_all)

                acc_verb = stat_accuracy_on_verbal(vr_all)
                mv = stat_mean_conf_verbal(vr_all)
                mt = stat_mean_conf_token_paired(vr_all)
                gap_acc = stat_overconf_vs_acc(vr_all)
                gap_tok = stat_overconf_vs_token(vr_all)

                # Bootstrap CIs: resample rows at the example level
                # (paired for overconf_vs_token; pairing preserved because
                # we resample the whole row).
                ci_acc = bootstrap_percentile_ci(
                    vr_all, stat_overconf_vs_acc, N_BOOT, SEED
                )
                ci_tok = bootstrap_percentile_ci(
                    vr_all, stat_overconf_vs_token, N_BOOT, SEED
                )

                rows_out.append({
                    "model": model,
                    "phrasing": phrasing,
                    "variant": v,
                    "n_all": n_all,
                    "n_verbal": n_verbal,
                    "n_paired": n_paired,
                    "vpr": round(vpr, 4),
                    "accuracy_on_verbal": round(acc_verb, 4),
                    "mean_conf_verbal": round(mv, 4),
                    "mean_conf_token_paired": round(mt, 4),
                    "overconf_vs_acc": round(gap_acc, 4),
                    "overconf_vs_acc_lo": round(ci_acc[0], 4),
                    "overconf_vs_acc_hi": round(ci_acc[1], 4),
                    "overconf_vs_token": round(gap_tok, 4),
                    "overconf_vs_token_lo": round(ci_tok[0], 4),
                    "overconf_vs_token_hi": round(ci_tok[1], 4),
                })

                # Reliability bins — compute both kinds on the SAME verbal rows
                vr_rows = _verbal_rows(vr_all)
                for kind, key, src in (
                    ("verbal", "conf_verbal", vr_rows),
                    ("token", "conf_token", vr_rows),
                ):
                    for b in reliability_bins(src, key):
                        rel_rows.append({
                            "model": model,
                            "phrasing": phrasing,
                            "variant": v,
                            "conf_kind": kind,
                            **b,
                        })

    return rows_out, rel_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"  {path.name}: empty (no cells matched)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  {path.name}: {len(rows)} rows")


def print_summary(rows):
    """Per-(model, phrasing) mean signed gap across variants that exist."""
    print()
    print("  Signed-confidence summary on MMLU-Pro:")
    print(f"    {'model':28s}  {'phrasing':15s}  {'overconf vs acc':>18s}  {'overconf vs tok':>18s}  n_var")
    buckets = defaultdict(lambda: {"acc": [], "tok": []})
    for r in rows:
        key = (r["model"], r["phrasing"])
        # VPR ≥ 0.80 filter — so numbers are directly comparable to Table 2
        if r["vpr"] >= 0.80:
            buckets[key]["acc"].append(r["overconf_vs_acc"])
            buckets[key]["tok"].append(r["overconf_vs_token"])
    for m in PRIMARY:
        for p in PHRASINGS:
            b = buckets[(m, p)]
            if not b["acc"]:
                continue
            mean_acc = sum(b["acc"]) / len(b["acc"])
            mean_tok = sum(b["tok"]) / len(b["tok"])
            print(f"    {m:28s}  {p:15s}  {mean_acc:>+18.4f}  {mean_tok:>+18.4f}  {len(b['acc'])}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print("Building signed-confidence table (MMLU-Pro, both phrasings)")
    rows, rel_rows = build_signed_confidence()
    write_csv(args.out / "mmlu_pro_signed_confidence.csv", rows)
    write_csv(args.out / "mmlu_pro_reliability_bins.csv", rel_rows)
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
