"""
scripts/build_observations.py

One-shot analysis driver for the Five Reliability Diagnostics paper.
Produces the six CSV tables the paper's §4 main-text figures and tables are built from.

Outputs (written to results/tables/):
  1. per_variant_vpr.csv                    — Diagnostic 3 main table
  2. normalization_shifts.csv               — Diagnostic 1 main table
  3. mmlu_pro_verbal_overconfidence.csv     — Diagnostic 2 main table
  4. format_change_drops.csv                — Diagnostic 4 main table
  5. h3_spread_family.csv                   — Diagnostic 5 main table (spread matrix)
  6. h3_spearman.csv                        — Diagnostic 5 supporting (ρ per dataset)

Methodology (Path-1, matches paper §3.3/§3.4):
  - Primary instruct set (5):
      llama-3.2-3b-instruct, phi-4-mini-instruct, gemma-3-4b-instruct,
      mistral-7b-instruct, qwen-2.5-7b-instruct
  - Primary datasets (5):
      classification: sst2, mnli, ag_news
      reasoning:      arc_challenge, mmlu_pro_reasoning
  - Variant sets:
      V_TOK = {surface_paraphrase, instruction_reorder, implicit_framing}      — 3 variants
      V_VRB = V_TOK ∪ {fewshot_3}                                                 — 4 variants
      V_ALL = V_VRB ∪ {format_change}                                             — 5 variants (full)
  - VPR threshold for ECE_verbal inclusion: 0.80 per cell.

Run: python3 scripts/build_observations.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
FULL_NEW = ROOT / "results" / "full"
FULL_OLD = ROOT / "results" / "full_unnormalized_backup"
OUT = ROOT / "results" / "tables"

PRIMARY_INSTRUCT = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]

ALL_INSTRUCT = [
    "llama-3.2-1b-instruct",
    "gemma-3-1b-instruct",
    "smollm2-1.7b-instruct",
    "qwen-2.5-3b-instruct",
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "deepseek-r1-distill-qwen-7b",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]

MODEL_SIZE_B = {
    "llama-3.2-1b-instruct": 1.0,
    "gemma-3-1b-instruct": 1.0,
    "smollm2-1.7b-instruct": 1.7,
    "qwen-2.5-3b-instruct": 3.1,
    "llama-3.2-3b-instruct": 3.2,
    "phi-4-mini-instruct": 3.8,
    "gemma-3-4b-instruct": 4.0,
    "deepseek-r1-distill-qwen-7b": 7.0,
    "mistral-7b-instruct": 7.2,
    "qwen-2.5-7b-instruct": 7.6,
}

MODEL_FAMILY = {
    "llama-3.2-1b-instruct": "llama",
    "gemma-3-1b-instruct": "gemma",
    "smollm2-1.7b-instruct": "smollm",
    "qwen-2.5-3b-instruct": "qwen",
    "llama-3.2-3b-instruct": "llama",
    "phi-4-mini-instruct": "phi",
    "gemma-3-4b-instruct": "gemma",
    "deepseek-r1-distill-qwen-7b": "deepseek",
    "mistral-7b-instruct": "mistral",
    "qwen-2.5-7b-instruct": "qwen",
}

CLF = ["sst2", "mnli", "ag_news"]
RSN = ["arc_challenge", "mmlu_pro_reasoning"]
VARIANTS_ALL = [
    "surface_paraphrase",
    "instruction_reorder",
    "fewshot_3",
    "format_change",
    "implicit_framing",
]
V_TOK = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
V_VRB = ["surface_paraphrase", "instruction_reorder", "fewshot_3", "implicit_framing"]
VPR_MIN = 0.80


# ────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ────────────────────────────────────────────────────────────────────────────

def load_summary(results_dir: Path, model: str, dataset: str) -> tuple[dict | None, str | None]:
    """Locate and load summary.json for (model, dataset), trying all task subdirs."""
    for task in ("classification", "reasoning", "qa"):
        p = results_dir / model / task / dataset / "summary.json"
        if p.exists():
            with open(p) as f:
                return json.load(f), task
    return None, None


def cell(summary: dict, variant: str) -> dict:
    """Safe extraction of a per-variant cell dict."""
    return summary.get("per_variant", {}).get(variant, {}) or {}


# ────────────────────────────────────────────────────────────────────────────
# Table 1: per_variant_vpr.csv  (Diagnostic 3)
# ────────────────────────────────────────────────────────────────────────────

def build_per_variant_vpr() -> pd.DataFrame:
    """VPR per (primary model, dataset, variant) cell. Flag Mistral surface_paraphrase."""
    rows = []
    for m in PRIMARY_INSTRUCT:
        for ds in CLF + RSN:
            summary, task = load_summary(FULL_NEW, m, ds)
            if summary is None:
                for v in VARIANTS_ALL:
                    rows.append({
                        "model": m, "task": None, "dataset": ds,
                        "variant": v, "vpr": None, "below_threshold": None,
                    })
                continue
            for v in VARIANTS_ALL:
                c = cell(summary, v)
                vpr = c.get("verbal_parse_rate")
                rows.append({
                    "model": m,
                    "task": task,
                    "dataset": ds,
                    "variant": v,
                    "vpr": vpr,
                    "below_threshold": (vpr is not None and vpr < VPR_MIN),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_variant_vpr.csv", index=False)

    # Diagnostics
    valid = df[df.vpr.notna()]
    below = valid[valid.vpr < VPR_MIN]
    print(f"  per_variant_vpr.csv: {len(df)} rows, {len(valid)} with VPR, {len(below)} below {VPR_MIN}")
    # Mistral surface_paraphrase specifically
    mistral_surf = df[(df.model == "mistral-7b-instruct") & (df.variant == "surface_paraphrase")]
    print("  Mistral surface_paraphrase VPR by dataset:")
    for _, r in mistral_surf.iterrows():
        v = r.vpr
        v_str = f"{v:.3f}" if v is not None and not pd.isna(v) else "—"
        print(f"    {r.dataset:<22} VPR = {v_str}")
    return df


# ────────────────────────────────────────────────────────────────────────────
# Table 2: normalization_shifts.csv  (Diagnostic 1)
# ────────────────────────────────────────────────────────────────────────────

def build_normalization_shifts() -> pd.DataFrame:
    """ECE_token before (raw) vs after (label-set normalized), per cell.

    Old data is in results/full_unnormalized_backup/ with the pre-fix
    extract_label_confidence (returns raw P(label)).  New data is in
    results/full/ with the fix applied (returns P(label) / ΣP(valid letters)).
    """
    rows = []
    for m in PRIMARY_INSTRUCT:
        for ds in CLF + RSN:
            new_s, task = load_summary(FULL_NEW, m, ds)
            old_s, _ = load_summary(FULL_OLD, m, ds)
            if new_s is None or old_s is None:
                continue
            for v in VARIANTS_ALL:
                new_c = cell(new_s, v)
                old_c = cell(old_s, v)
                new_et = new_c.get("ece_token")
                old_et = old_c.get("ece_token")
                if new_et is None or old_et is None:
                    continue
                delta = new_et - old_et
                rows.append({
                    "model": m,
                    "task": task,
                    "dataset": ds,
                    "variant": v,
                    "ece_token_unnormalized": old_et,
                    "ece_token_normalized": new_et,
                    "delta": delta,
                    "abs_delta": abs(delta),
                })
    df = pd.DataFrame(rows).sort_values("abs_delta", ascending=False).reset_index(drop=True)
    df.to_csv(OUT / "normalization_shifts.csv", index=False)

    n = len(df)
    mean_abs = df.abs_delta.mean()
    max_abs = df.abs_delta.max()
    frac_05 = (df.abs_delta > 0.05).mean()
    frac_20 = (df.abs_delta > 0.20).mean()
    print(f"  normalization_shifts.csv: {n} cells")
    print(f"    mean |Δ| = {mean_abs:.4f}")
    print(f"    max  |Δ| = {max_abs:.4f}   (top row: {df.iloc[0]['model']} / {df.iloc[0]['dataset']} / {df.iloc[0]['variant']})")
    print(f"    frac |Δ| > 0.05: {frac_05:.2%}")
    print(f"    frac |Δ| > 0.20: {frac_20:.2%}")
    # Separate diagnostics by variant (format_change is expected to be the biggest mover)
    print("    mean |Δ| by variant:")
    for v in VARIANTS_ALL:
        sub = df[df.variant == v]
        if len(sub) == 0:
            continue
        print(f"      {v:<22} n={len(sub):>3}  mean |Δ|={sub.abs_delta.mean():.4f}  max |Δ|={sub.abs_delta.max():.4f}")

    # Save aggregate summary too
    summary_rows = [{
        "scope": "all cells",
        "n": n,
        "mean_abs_delta": mean_abs,
        "median_abs_delta": float(df.abs_delta.median()),
        "max_abs_delta": max_abs,
        "frac_above_0_05": frac_05,
        "frac_above_0_20": frac_20,
    }]
    for v in VARIANTS_ALL:
        sub = df[df.variant == v]
        if len(sub) == 0:
            continue
        summary_rows.append({
            "scope": f"variant={v}",
            "n": len(sub),
            "mean_abs_delta": sub.abs_delta.mean(),
            "median_abs_delta": float(sub.abs_delta.median()),
            "max_abs_delta": sub.abs_delta.max(),
            "frac_above_0_05": (sub.abs_delta > 0.05).mean(),
            "frac_above_0_20": (sub.abs_delta > 0.20).mean(),
        })
    pd.DataFrame(summary_rows).to_csv(OUT / "normalization_shifts_summary.csv", index=False)
    return df


# ────────────────────────────────────────────────────────────────────────────
# Table 3: mmlu_pro_verbal_overconfidence.csv  (Diagnostic 2)
# ────────────────────────────────────────────────────────────────────────────

def build_mmlu_pro() -> pd.DataFrame:
    """Per primary model, MMLU-Pro Path-1 aggregated metrics."""
    rows = []
    for m in PRIMARY_INSTRUCT:
        summary, _ = load_summary(FULL_NEW, m, "mmlu_pro_reasoning")
        if summary is None:
            continue
        accs, toks, vrbs, gaps, vprs = [], [], [], [], []
        for v in V_TOK:
            c = cell(summary, v)
            acc, et, ev, vpr = c.get("accuracy"), c.get("ece_token"), c.get("ece_verbal"), c.get("verbal_parse_rate")
            if acc is not None:
                accs.append(acc)
            if et is not None:
                toks.append(et)
            if vpr is not None:
                vprs.append(vpr)
            # ECE_verbal and ECE_gap require VPR ≥ 0.80 at the cell
            if ev is not None and vpr is not None and vpr >= VPR_MIN:
                vrbs.append(ev)
                if et is not None:
                    gaps.append(ev - et)
        rows.append({
            "model": m,
            "accuracy_mean": np.mean(accs) if accs else None,
            "ece_token_mean": np.mean(toks) if toks else None,
            "ece_verbal_mean": np.mean(vrbs) if vrbs else None,
            "ece_gap_mean": np.mean(gaps) if gaps else None,
            "mean_vpr": np.mean(vprs) if vprs else None,
            "n_cells_valid_for_gap": len(gaps),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mmlu_pro_verbal_overconfidence.csv", index=False)
    print(f"  mmlu_pro_verbal_overconfidence.csv: {len(df)} primary models")
    print("    ECE_gap range on MMLU-Pro:")
    for _, r in df.iterrows():
        g = r["ece_gap_mean"]
        g_str = f"{g:+.3f}" if g is not None and not pd.isna(g) else "—"
        print(f"      {r['model']:<28} ECE_gap = {g_str}  (n={r['n_cells_valid_for_gap']})")
    return df


# ────────────────────────────────────────────────────────────────────────────
# Table 4: format_change_drops.csv  (Diagnostic 4)
# ────────────────────────────────────────────────────────────────────────────

def build_format_change_drops() -> pd.DataFrame:
    """ARC-C accuracy collapse under `format_change` vs mean of other 4 variants,
    for every instruct model (primary + supplementary)."""
    rows = []
    for m in ALL_INSTRUCT:
        summary, _ = load_summary(FULL_NEW, m, "arc_challenge")
        if summary is None:
            continue
        pv = summary.get("per_variant", {})
        fc_cell = pv.get("format_change", {}) or {}
        fc_acc = fc_cell.get("accuracy")
        other_accs = [pv[v]["accuracy"] for v in pv
                      if v != "format_change" and "accuracy" in (pv[v] or {})]
        if fc_acc is None or not other_accs:
            continue
        mean_other = float(np.mean(other_accs))
        rows.append({
            "model": m,
            "family": MODEL_FAMILY.get(m, "?"),
            "size_b": MODEL_SIZE_B.get(m),
            "is_primary": m in PRIMARY_INSTRUCT,
            "arc_c_mean_other4_acc": mean_other,
            "arc_c_format_change_acc": fc_acc,
            "drop_abs": fc_acc - mean_other,
            "drop_pct": 100.0 * (fc_acc - mean_other) / mean_other if mean_other else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "format_change_drops.csv", index=False)
    primary = df[df.is_primary]
    print(f"  format_change_drops.csv: {len(df)} models ({len(primary)} primary)")
    if len(primary) > 0:
        min_pct = primary.drop_pct.min()
        max_pct = primary.drop_pct.max()
        print(f"    primary-model drop range: {min_pct:.1f}% to {max_pct:.1f}% (on ARC-C)")
    return df


# ────────────────────────────────────────────────────────────────────────────
# Table 5: h3_spread_family.csv + Table 6: h3_spearman.csv  (Diagnostic 5)
# ────────────────────────────────────────────────────────────────────────────

def _spread_excl_format_change(summary: dict) -> float | None:
    """Recompute spread (max − min accuracy) over 4 non-format_change variants from summary.json."""
    pv = summary.get("per_variant", {})
    accs = [pv[v]["accuracy"] for v in pv
            if v != "format_change" and "accuracy" in (pv[v] or {})]
    if len(accs) < 2:
        return None
    return float(max(accs) - min(accs))


def build_h3() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spread per (instruct model, dataset) and Spearman ρ(size, spread) per dataset."""
    # Spread matrix
    spread_rows = []
    for m in ALL_INSTRUCT:
        row = {"model": m, "size_b": MODEL_SIZE_B[m], "family": MODEL_FAMILY[m]}
        for ds in CLF + RSN:
            summary, _ = load_summary(FULL_NEW, m, ds)
            row[ds] = _spread_excl_format_change(summary) if summary else None
        spread_rows.append(row)
    spread = pd.DataFrame(spread_rows)
    spread.to_csv(OUT / "h3_spread_family.csv", index=False)
    print(f"  h3_spread_family.csv: {len(spread)} instruct models × {len(CLF + RSN)} datasets")

    # Spearman ρ per dataset
    rho_rows = []
    for ds in CLF + RSN:
        valid = spread[["size_b", ds]].dropna()
        if len(valid) < 3:
            continue
        rho, p = spearmanr(valid["size_b"], valid[ds])
        rho_rows.append({
            "dataset": ds,
            "n_models": len(valid),
            "spearman_rho": rho,
            "p_value": p,
            "p_gt_0_10": p > 0.10,
        })
    rho_df = pd.DataFrame(rho_rows)
    rho_df.to_csv(OUT / "h3_spearman.csv", index=False)
    print("  h3_spearman.csv: Spearman ρ(size, spread) per dataset")
    for _, r in rho_df.iterrows():
        sig = "n.s." if r.p_value > 0.10 else "marginal" if r.p_value > 0.05 else "sig"
        print(f"    {r.dataset:<22} ρ = {r.spearman_rho:+.3f}  p = {r.p_value:.3f}  ({sig})")
    return spread, rho_df


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing tables to: {OUT}")
    print()
    print("Diagnostic 3 — Per-variant VPR")
    build_per_variant_vpr()
    print()
    print("Diagnostic 1 — Normalization shift")
    build_normalization_shifts()
    print()
    print("Diagnostic 2 — MMLU-Pro verbal overconfidence")
    build_mmlu_pro()
    print()
    print("Diagnostic 4 — format_change collapse")
    build_format_change_drops()
    print()
    print("Diagnostic 5 — Robustness spread and Spearman")
    build_h3()
    print()
    print("All tables written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
