"""
Build Tables 2b / 3b — decimal_01 vs percent_0_100 alt-phrasing comparison.

Context (from NeurIPS ED reviewer remediation plan)
---------------------------------------------------
The original paper used a single verbal-elicitation phrasing (Tian-style
``decimal_01``).  Reviewer weakness #2 asked: do D2 and D3 change under
alternative phrasings?  We reran D2 (5 primary models × MMLU-Pro) and D3
(Mistral-7B × 5 datasets) under a structurally different phrasing
(``percent_0_100`` — Xiong-style interrogative percentage; see
``configs/verbal_suffixes.yaml``).

This script joins the two phrasing runs on matching (model, task, dataset,
variant) cells and produces two comparison tables with paired 95% bootstrap
CIs.

Outputs (``results/tables/``)
-----------------------------
  table_2b_mmlu_pro_phrasing_comparison.csv
    One row per (model, variant) on MMLU-Pro.  Columns:
      ece_token, ece_verbal_decimal, ece_verbal_percent,
      ece_gap_decimal, ece_gap_percent, delta_gap,
      + CIs on ece_gap under each phrasing,
      + vpr_decimal / vpr_percent,
      + n_examples.
    ece_token is phrasing-invariant (same underlying mc_conf_probs) so it is
    reported once; the two ece_verbal columns / ECE_gap columns are the
    quantities that could move.

  table_3b_mistral_vpr_phrasing_comparison.csv
    One row per (dataset, variant) for Mistral-7B-Instruct.  Columns:
      vpr_decimal, vpr_percent, delta_vpr,
      + CIs on VPR under each phrasing,
      + n_examples.
    Paper's D3 claim is specifically about surface_paraphrase; other
    variants are included as supplementary context.

Usage
-----
    python scripts/build_alt_phrasing_tables.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.bootstrap import (  # noqa: E402
    bootstrap_percentile_ci,
    ece_from_rows,
    vpr_from_rows,
)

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
MISTRAL = "mistral-7b-instruct"
MISTRAL_DATASETS = [
    ("classification", "sst2"),
    ("classification", "mnli"),
    ("classification", "ag_news"),
    ("reasoning", "arc_challenge"),
    ("reasoning", "mmlu_pro_reasoning"),
]

N_BOOT = 1000
SEED = 42


def load_rows(path: Path) -> list[dict]:
    """Read per_example.jsonl → list of row dicts."""
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def locate_per_example(model: str, task: str, dataset: str, suffix: str) -> Path:
    """decimal_01 lives at the bare cell; alt phrasings live in a subdir."""
    if suffix == "decimal_01":
        return FULL / model / task / dataset / "per_example.jsonl"
    return FULL / model / task / dataset / f"verbal_{suffix}" / "per_example.jsonl"


def group_by_variant(rows: list[dict]) -> dict[str, list[dict]]:
    grp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        v = r.get("variant")
        if v:
            grp[v].append(r)
    return grp


def ece_token_stat(rows):
    return ece_from_rows(rows, "conf_token")


def ece_verbal_stat(rows):
    return ece_from_rows(rows, "conf_verbal")


def ece_gap_stat(rows):
    return ece_verbal_stat(rows) - ece_token_stat(rows)


def bootstrap_both_phrasings_ece_gap(
    rows_dec: list[dict], rows_pct: list[dict]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Independent CIs on ECE_gap for each phrasing (same cell, not paired —
    the two runs had different verbal prompts so examples aren't paired by
    content beyond id)."""
    ci_dec = bootstrap_percentile_ci(rows_dec, ece_gap_stat, N_BOOT, SEED)
    ci_pct = bootstrap_percentile_ci(rows_pct, ece_gap_stat, N_BOOT, SEED)
    return ci_dec, ci_pct


def bootstrap_both_phrasings_vpr(
    rows_dec: list[dict], rows_pct: list[dict]
) -> tuple[tuple[float, float], tuple[float, float]]:
    ci_dec = bootstrap_percentile_ci(rows_dec, vpr_from_rows, N_BOOT, SEED)
    ci_pct = bootstrap_percentile_ci(rows_pct, vpr_from_rows, N_BOOT, SEED)
    return ci_dec, ci_pct


# ── Table 2b: MMLU-Pro ECE_gap × phrasing ─────────────────────────────────

def build_table_2b() -> list[dict]:
    rows_out = []
    task, dataset = "reasoning", "mmlu_pro_reasoning"
    for model in PRIMARY:
        dec_rows = group_by_variant(load_rows(locate_per_example(model, task, dataset, "decimal_01")))
        pct_rows = group_by_variant(load_rows(locate_per_example(model, task, dataset, "percent_0_100")))
        for v in VARIANTS:
            rd, rp = dec_rows.get(v, []), pct_rows.get(v, [])
            if not rd and not rp:
                continue
            n_dec, n_pct = len(rd), len(rp)

            eceT = ece_token_stat(rd) if rd else float("nan")  # phrasing-invariant
            eceV_dec = ece_verbal_stat(rd) if rd else float("nan")
            eceV_pct = ece_verbal_stat(rp) if rp else float("nan")
            gap_dec = eceV_dec - eceT if rd else float("nan")
            gap_pct = (eceV_pct - eceT) if rp else float("nan")
            vpr_dec = vpr_from_rows(rd) if rd else float("nan")
            vpr_pct = vpr_from_rows(rp) if rp else float("nan")

            (gap_dec_lo, gap_dec_hi), (gap_pct_lo, gap_pct_hi) = (
                bootstrap_both_phrasings_ece_gap(rd, rp)
            )
            rows_out.append({
                "model": model,
                "variant": v,
                "n_decimal": n_dec,
                "n_percent": n_pct,
                "ece_token": round(eceT, 4),
                "ece_verbal_decimal": round(eceV_dec, 4),
                "ece_verbal_percent": round(eceV_pct, 4),
                "ece_gap_decimal": round(gap_dec, 4),
                "ece_gap_decimal_lo": round(gap_dec_lo, 4),
                "ece_gap_decimal_hi": round(gap_dec_hi, 4),
                "ece_gap_percent": round(gap_pct, 4),
                "ece_gap_percent_lo": round(gap_pct_lo, 4),
                "ece_gap_percent_hi": round(gap_pct_hi, 4),
                "delta_gap": round(gap_pct - gap_dec, 4),
                "vpr_decimal": round(vpr_dec, 4),
                "vpr_percent": round(vpr_pct, 4),
            })
    return rows_out


# ── Table 3b: Mistral VPR × dataset × phrasing ────────────────────────────

def build_table_3b() -> list[dict]:
    rows_out = []
    for task, dataset in MISTRAL_DATASETS:
        dec_rows = group_by_variant(load_rows(locate_per_example(MISTRAL, task, dataset, "decimal_01")))
        pct_rows = group_by_variant(load_rows(locate_per_example(MISTRAL, task, dataset, "percent_0_100")))
        for v in VARIANTS:
            rd, rp = dec_rows.get(v, []), pct_rows.get(v, [])
            if not rd and not rp:
                continue
            vpr_dec = vpr_from_rows(rd) if rd else float("nan")
            vpr_pct = vpr_from_rows(rp) if rp else float("nan")
            (vpr_dec_lo, vpr_dec_hi), (vpr_pct_lo, vpr_pct_hi) = (
                bootstrap_both_phrasings_vpr(rd, rp)
            )
            rows_out.append({
                "dataset": dataset,
                "variant": v,
                "n_decimal": len(rd),
                "n_percent": len(rp),
                "vpr_decimal": round(vpr_dec, 4),
                "vpr_decimal_lo": round(vpr_dec_lo, 4),
                "vpr_decimal_hi": round(vpr_dec_hi, 4),
                "vpr_percent": round(vpr_pct, 4),
                "vpr_percent_lo": round(vpr_pct_lo, 4),
                "vpr_percent_hi": round(vpr_pct_hi, 4),
                "delta_vpr": round(vpr_pct - vpr_dec, 4),
            })
    return rows_out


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


def print_summary_2b(rows: list[dict]) -> None:
    """Per-model aggregate: mean ECE_gap under each phrasing, across variants
    with both runs present."""
    print()
    print("  D2 robustness summary — per-model mean ECE_gap on MMLU-Pro:")
    per_model = defaultdict(lambda: {"dec": [], "pct": []})
    for r in rows:
        if r["n_decimal"] > 0 and r["n_percent"] > 0:
            per_model[r["model"]]["dec"].append(r["ece_gap_decimal"])
            per_model[r["model"]]["pct"].append(r["ece_gap_percent"])
    print(f"    {'model':30s}  {'decimal':>10s}  {'percent':>10s}  {'Δ':>8s}  sign?")
    for m in PRIMARY:
        d = per_model[m]["dec"]
        p = per_model[m]["pct"]
        if not d or not p:
            continue
        mean_d = sum(d) / len(d)
        mean_p = sum(p) / len(p)
        agree = "✓ same sign" if (mean_d > 0) == (mean_p > 0) else "✗ flipped"
        print(f"    {m:30s}  {mean_d:>+10.4f}  {mean_p:>+10.4f}  {mean_p - mean_d:>+8.4f}  {agree}")


def print_summary_3b(rows: list[dict]) -> None:
    print()
    print("  D3 robustness summary — Mistral surface_paraphrase VPR:")
    print(f"    {'dataset':22s}  {'decimal':>10s}  {'percent':>10s}  {'Δ':>8s}")
    for r in rows:
        if r["variant"] != "surface_paraphrase":
            continue
        print(f"    {r['dataset']:22s}  {r['vpr_decimal']:>10.3f}  {r['vpr_percent']:>10.3f}  {r['delta_vpr']:>+8.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print("Building Table 2b (MMLU-Pro ECE_gap × phrasing)")
    rows_2b = build_table_2b()
    write_csv(args.out / "table_2b_mmlu_pro_phrasing_comparison.csv", rows_2b)
    print_summary_2b(rows_2b)

    print()
    print("Building Table 3b (Mistral VPR × dataset × phrasing)")
    rows_3b = build_table_3b()
    write_csv(args.out / "table_3b_mistral_vpr_phrasing_comparison.csv", rows_3b)
    print_summary_3b(rows_3b)

    return 0


if __name__ == "__main__":
    sys.exit(main())
