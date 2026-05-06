"""
Compute bootstrap 95% confidence intervals on robustness spread values.

For each model × dataset pair, reads per_example.jsonl, resamples accuracy
per prompt variant n=1000 times, recomputes spread = max_acc − min_acc
(excluding format_change), and reports [2.5th, 97.5th] percentile CI.

Output:
    results/tables/bootstrap_ci.csv  — model, dataset, spread_obs, ci_lo, ci_hi

Usage:
    python scripts/compute_bootstrap_ci.py
    python scripts/compute_bootstrap_ci.py --results results/full --n 2000
    python scripts/compute_bootstrap_ci.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.bootstrap import (
    bootstrap_percentile_ci,
    ece_from_rows,
    vpr_from_rows,
    accuracy_from_rows,
)

# Primary instruct set — matches paper §3.1
PRIMARY_MODELS = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]
# Variants passing VPR ≥ 0.80 on MMLU-Pro for D2 ECE_gap aggregation
D2_VALID_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
VPR_THRESHOLD = 0.80

TASK_MAP = {
    "sst2": "classification", "mnli": "classification", "ag_news": "classification",
    "arc_challenge": "reasoning", "mmlu_pro_reasoning": "reasoning",
    "squad2": "qa", "triviaqa": "qa",
}
DATASETS = list(TASK_MAP.keys())
EXCLUDE_VARIANT = "format_change"

MODEL_META = {
    "smollm2-1.7b-instruct":  {"display": "SmolLM2-1.7B"},
    "llama-3.2-3b-base":      {"display": "Llama-3.2-3B (base)"},
    "llama-3.2-3b-instruct":  {"display": "Llama-3.2-3B"},
    "phi-4-mini-instruct":    {"display": "Phi-4-mini-3.8B"},
    "gemma-3-4b-base":        {"display": "Gemma-3-4B (base)"},
    "gemma-3-4b-instruct":    {"display": "Gemma-3-4B"},
    "mistral-7b-instruct":    {"display": "Mistral-7B"},
    "qwen-2.5-7b-instruct":   {"display": "Qwen-2.5-7B"},
    "qwen-2.5-3b-base":       {"display": "Qwen-2.5-3B (base)"},
    "qwen-2.5-3b-instruct":   {"display": "Qwen-2.5-3B"},
}


def load_examples(results_dir: Path, model: str, ds: str) -> list[dict]:
    """Load per_example.jsonl for a model/dataset pair."""
    task = TASK_MAP.get(ds)
    if task is None:
        return []
    p = results_dir / model / task / ds / "per_example.jsonl"
    if not p.exists():
        return []
    rows = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def observed_spread(examples: list[dict]) -> float:
    """Compute spread (max − min variant accuracy) excluding format_change."""
    by_variant: dict[str, list[int]] = defaultdict(list)
    for ex in examples:
        v = ex.get("variant", "")
        if v == EXCLUDE_VARIANT:
            continue
        correct = int(bool(ex.get("correct", False)))
        by_variant[v].append(correct)
    if len(by_variant) < 2:
        return float("nan")
    accs = [np.mean(v) for v in by_variant.values()]
    return float(max(accs) - min(accs))


def bootstrap_spread_ci(
    examples: list[dict],
    n_resamples: int = 1000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Return (ci_lo, ci_hi) 95% bootstrap CI on spread."""
    if rng is None:
        rng = np.random.default_rng()

    # Group example indices by variant (excluding format_change)
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        v = ex.get("variant", "")
        if v != EXCLUDE_VARIANT:
            by_variant[v].append(ex)

    variants = list(by_variant.keys())
    if len(variants) < 2:
        return float("nan"), float("nan")

    # Convert to arrays: shape (n_variants, n_examples_per_variant)
    # Variants may have different counts — resample each independently.
    variant_arrays = {
        v: np.array([int(bool(ex.get("correct", False))) for ex in by_variant[v]])
        for v in variants
    }

    boot_spreads = []
    for _ in range(n_resamples):
        accs = []
        for v in variants:
            arr = variant_arrays[v]
            sample = rng.choice(arr, size=len(arr), replace=True)
            accs.append(float(np.mean(sample)))
        boot_spreads.append(max(accs) - min(accs))

    lo = float(np.percentile(boot_spreads, 2.5))
    hi = float(np.percentile(boot_spreads, 97.5))
    return lo, hi


def fmt(v: float, d: int = 3) -> str:
    if math.isnan(v):
        return "—"
    return f"{v:.{d}f}"


# ── Metric: D5 spread (existing) ───────────────────────────────────────────

def run_metric_spread(args, results_dir: Path, out_dir: Path) -> Path:
    """Original behaviour: spread CI per (model, dataset)."""
    rng = np.random.default_rng(args.seed)
    if args.models is None:
        models = sorted(p.name for p in results_dir.iterdir() if p.is_dir())
    else:
        models = args.models

    headers = ["metric", "model", "dataset", "point", "ci_lo", "ci_hi", "ci_width", "n"]
    rows = []
    for model in models:
        for ds in args.datasets:
            examples = load_examples(results_dir, model, ds)
            if not examples:
                continue
            sp_obs = observed_spread(examples)
            ci_lo, ci_hi = bootstrap_spread_ci(examples, n_resamples=args.n_resamples, rng=rng)
            ci_width = ci_hi - ci_lo if not math.isnan(ci_lo) else float("nan")
            display = MODEL_META.get(model, {}).get("display", model)
            rows.append(["spread", model, ds, fmt(sp_obs), fmt(ci_lo), fmt(ci_hi), fmt(ci_width), len(examples)])
            print(f"  {display:30s}  {ds:22s}  spread={fmt(sp_obs)}  [{fmt(ci_lo)}, {fmt(ci_hi)}]  n={len(examples)}")
    return _write_csv(out_dir / "bootstrap_ci_spread.csv", headers, rows)


# ── Metric: D1 mean |Δ| per variant (cell-level resample) ─────────────────

def run_metric_d1_delta(args, results_dir: Path, out_dir: Path) -> Path:
    """Resample cells (rows of normalization_shifts.csv) per variant; bootstrap
    mean |Δ| — answers 'how confident are we in Table 1's per-variant mean |Δ|
    given our 25-cell-per-variant sample?'."""
    shifts_csv = Path(args.shifts_csv) if args.shifts_csv else (
        ROOT / "results" / "tables" / "normalization_shifts.csv"
    )
    if not shifts_csv.exists():
        raise FileNotFoundError(f"Missing {shifts_csv}; D1 delta CI needs normalization_shifts.csv")

    by_variant: dict[str, list[float]] = defaultdict(list)
    with open(shifts_csv) as f:
        r = csv.DictReader(f)
        for row in r:
            v = row.get("variant", "")
            try:
                by_variant[v].append(abs(float(row["abs_delta"])))
            except (KeyError, ValueError):
                continue

    headers = ["metric", "variant", "mean_abs_delta", "ci_lo", "ci_hi", "ci_width", "n_cells"]
    rows = []
    # All-cells aggregate first
    all_deltas = [d for lst in by_variant.values() for d in lst]
    lo, hi = bootstrap_percentile_ci(
        all_deltas, np.mean, n_resamples=args.n_resamples, seed=args.seed
    )
    mean_all = float(np.mean(all_deltas))
    rows.append(["d1_delta", "ALL", fmt(mean_all), fmt(lo), fmt(hi), fmt(hi - lo), len(all_deltas)])
    print(f"  ALL variants                  mean|Δ|={fmt(mean_all)}  [{fmt(lo)}, {fmt(hi)}]  n={len(all_deltas)}")

    for variant in sorted(by_variant.keys()):
        deltas = by_variant[variant]
        if not deltas:
            continue
        lo, hi = bootstrap_percentile_ci(
            deltas, np.mean, n_resamples=args.n_resamples, seed=args.seed,
        )
        mean_v = float(np.mean(deltas))
        rows.append(["d1_delta", variant, fmt(mean_v), fmt(lo), fmt(hi), fmt(hi - lo), len(deltas)])
        print(f"  {variant:30s}  mean|Δ|={fmt(mean_v)}  [{fmt(lo)}, {fmt(hi)}]  n={len(deltas)}")

    return _write_csv(out_dir / "bootstrap_ci_d1_delta.csv", headers, rows)


# ── Metric: D2 ECE_gap per model on MMLU-Pro (stratified example resample) ─

def run_metric_d2_gap(args, results_dir: Path, out_dir: Path) -> Path:
    """Per primary model: stratified example-level bootstrap of ECE_gap on
    MMLU-Pro, averaged across variants passing VPR ≥ 0.80."""
    models = args.models or PRIMARY_MODELS

    headers = ["metric", "model", "ece_gap", "ci_lo", "ci_hi", "ci_width", "n_variants_used", "n_examples"]
    rows = []
    for model in models:
        examples = load_examples(results_dir, model, "mmlu_pro_reasoning")
        if not examples:
            continue
        # Group by variant and filter to VPR ≥ 0.80 among D2_VALID_VARIANTS
        by_variant: dict[str, list[dict]] = defaultdict(list)
        for ex in examples:
            v = ex.get("variant", "")
            if v in D2_VALID_VARIANTS:
                by_variant[v].append(ex)
        kept_variants = [
            v for v, rows_v in by_variant.items()
            if vpr_from_rows(rows_v) >= VPR_THRESHOLD and len(rows_v) >= 20
        ]
        if not kept_variants:
            print(f"  {model:30s}  no variants pass VPR ≥ {VPR_THRESHOLD}")
            continue

        # Point estimate: mean across variants of (ECE_verbal − ECE_token)
        gaps = []
        for v in kept_variants:
            r = by_variant[v]
            gaps.append(ece_from_rows(r, "conf_verbal") - ece_from_rows(r, "conf_token"))
        gap_obs = float(np.mean(gaps))

        # Bootstrap: stratified resample within each kept variant, recompute
        # variant gaps, mean across variants.
        rng = np.random.default_rng(args.seed)
        n_total_ex = sum(len(by_variant[v]) for v in kept_variants)
        boots = np.empty(args.n_resamples, dtype=float)
        for b in range(args.n_resamples):
            strat_gaps = []
            for v in kept_variants:
                rows_v = by_variant[v]
                idx = rng.integers(0, len(rows_v), size=len(rows_v))
                sample = [rows_v[int(i)] for i in idx]
                strat_gaps.append(
                    ece_from_rows(sample, "conf_verbal") - ece_from_rows(sample, "conf_token")
                )
            boots[b] = float(np.mean(strat_gaps))
        lo = float(np.percentile(boots, 2.5))
        hi = float(np.percentile(boots, 97.5))

        display = MODEL_META.get(model, {}).get("display", model)
        rows.append(["d2_gap", model, fmt(gap_obs), fmt(lo), fmt(hi), fmt(hi - lo),
                     len(kept_variants), n_total_ex])
        print(f"  {display:30s}  gap={fmt(gap_obs)}  [{fmt(lo)}, {fmt(hi)}]  variants={len(kept_variants)}  n={n_total_ex}")

    return _write_csv(out_dir / "bootstrap_ci_d2_gap.csv", headers, rows)


# ── Metric: D3 VPR per (model, dataset, variant) ──────────────────────────

def run_metric_d3_vpr(args, results_dir: Path, out_dir: Path) -> Path:
    """Example-level bootstrap of VPR for targeted (model, dataset, variant)
    cells.  Default target is Mistral-7B × surface_paraphrase × all 5 datasets
    (the D3 case).  Use --models/--datasets/--variants to target others."""
    model_ids = args.models or ["mistral-7b-instruct"]
    datasets = args.datasets
    variants = args.variants or ["surface_paraphrase"]

    headers = ["metric", "model", "dataset", "variant", "vpr", "ci_lo", "ci_hi", "ci_width", "n"]
    rows = []
    for model in model_ids:
        for ds in datasets:
            examples = load_examples(results_dir, model, ds)
            if not examples:
                continue
            for variant in variants:
                cell_rows = [r for r in examples if r.get("variant") == variant]
                if not cell_rows:
                    continue
                vpr_obs = vpr_from_rows(cell_rows)
                lo, hi = bootstrap_percentile_ci(
                    cell_rows, vpr_from_rows,
                    n_resamples=args.n_resamples, seed=args.seed,
                )
                display = MODEL_META.get(model, {}).get("display", model)
                rows.append(["d3_vpr", model, ds, variant, fmt(vpr_obs, 3),
                             fmt(lo, 3), fmt(hi, 3), fmt(hi - lo, 3), len(cell_rows)])
                print(f"  {display:20s}  {ds:22s}  {variant:20s}  VPR={fmt(vpr_obs)}  [{fmt(lo)}, {fmt(hi)}]  n={len(cell_rows)}")

    return _write_csv(out_dir / "bootstrap_ci_d3_vpr.csv", headers, rows)


# ── Metric: D4 format_change accuracy drop (paired example resample) ──────

def run_metric_d4_drop(args, results_dir: Path, out_dir: Path) -> Path:
    """Per (model, dataset): paired resample of (surface_paraphrase,
    format_change) accuracy at example id level; bootstrap the drop
    acc_surf − acc_fmt."""
    models = args.models or PRIMARY_MODELS
    datasets = args.datasets

    headers = ["metric", "model", "dataset", "acc_surf", "acc_fmt", "drop", "ci_lo", "ci_hi", "ci_width", "n_paired"]
    rows = []
    for model in models:
        for ds in datasets:
            examples = load_examples(results_dir, model, ds)
            if not examples:
                continue
            # Pair by example id across the two variants
            surf = {r["id"]: int(bool(r.get("correct"))) for r in examples if r.get("variant") == "surface_paraphrase"}
            fmt_ = {r["id"]: int(bool(r.get("correct"))) for r in examples if r.get("variant") == "format_change"}
            common_ids = sorted(set(surf) & set(fmt_))
            if not common_ids:
                continue
            paired = np.array([[surf[i], fmt_[i]] for i in common_ids], dtype=int)  # (n,2)
            acc_s = float(paired[:, 0].mean())
            acc_f = float(paired[:, 1].mean())
            drop_obs = acc_s - acc_f

            def drop_stat(sample):
                a = np.asarray(sample)
                return float(a[:, 0].mean() - a[:, 1].mean())
            lo, hi = bootstrap_percentile_ci(
                paired, drop_stat, n_resamples=args.n_resamples, seed=args.seed,
            )
            display = MODEL_META.get(model, {}).get("display", model)
            rows.append(["d4_drop", model, ds, fmt(acc_s), fmt(acc_f), fmt(drop_obs),
                         fmt(lo), fmt(hi), fmt(hi - lo), len(common_ids)])
            print(f"  {display:25s}  {ds:22s}  drop={fmt(drop_obs)}  [{fmt(lo)}, {fmt(hi)}]  n={len(common_ids)}")

    return _write_csv(out_dir / "bootstrap_ci_d4_drop.csv", headers, rows)


def _write_csv(path: Path, headers: list[str], rows: list[list]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"\nWrote {path.relative_to(ROOT)}  ({len(rows)} rows)")
    return path


METRIC_RUNNERS = {
    "spread": run_metric_spread,
    "d1_delta": run_metric_d1_delta,
    "d2_gap": run_metric_d2_gap,
    "d3_vpr": run_metric_d3_vpr,
    "d4_drop": run_metric_d4_drop,
    "all": None,  # handled in main
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", default="spread",
                   choices=list(METRIC_RUNNERS.keys()),
                   help="Which CI to compute (see module docstring).")
    p.add_argument("--results", default=str(ROOT / "results" / "full"))
    p.add_argument("--out", default=str(ROOT / "results" / "tables"))
    p.add_argument("--models", nargs="+", default=None,
                   help="Model IDs to include (default: metric-specific).")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--variants", nargs="+", default=None,
                   help="Variants to include (used by d3_vpr).")
    p.add_argument("--shifts-csv", default=None,
                   help="Path to normalization_shifts.csv (used by d1_delta).")
    p.add_argument("-n", "--n-resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nBootstrap CI  metric={args.metric}  n={args.n_resamples}  seed={args.seed}")
    print(f"Results dir:  {results_dir}")
    print()

    if args.metric == "all":
        for m in ["spread", "d1_delta", "d2_gap", "d3_vpr", "d4_drop"]:
            print(f"\n=== {m} ===")
            METRIC_RUNNERS[m](args, results_dir, out_dir)
    else:
        METRIC_RUNNERS[args.metric](args, results_dir, out_dir)


if __name__ == "__main__":
    main()
