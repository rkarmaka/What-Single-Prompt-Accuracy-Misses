"""
Build paper tables from results/full/ summary files.

Reads all summary.json files and efficiency.json files and outputs
clean CSV tables ready for the paper. Also prints ASCII previews.

Output files (results/tables/):
    accuracy_table.csv         -- model × dataset accuracy (surface_paraphrase)
    robustness_table.csv       -- model × dataset spread (excl. format_change)
    calibration_table.csv      -- ECE_verbal + VPR for primary datasets
    efficiency_table.csv       -- tokens/sec, latency, VRAM, size
    format_change_table.csv    -- CoT-catastrophe: format_change vs mean_other4
    ablation_table.csv         -- base vs instruct: accuracy + calibration + spread

Usage:
    python scripts/build_tables.py
    python scripts/build_tables.py --results results/full --out results/tables
    python scripts/build_tables.py --latex        # also write .tex versions
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── Model metadata ────────────────────────────────────────────────────────────

MODEL_META = {
    "smollm2-1.7b-instruct":  {"size_b": 1.7, "family": "smollm",  "variant": "instruct", "display": "SmolLM2-1.7B"},
    "llama-3.2-3b-base":      {"size_b": 3.2, "family": "llama",   "variant": "base",     "display": "Llama-3.2-3B (base)"},
    "llama-3.2-3b-instruct":  {"size_b": 3.2, "family": "llama",   "variant": "instruct", "display": "Llama-3.2-3B"},
    "phi-4-mini-instruct":    {"size_b": 3.8, "family": "phi",     "variant": "instruct", "display": "Phi-4-mini-3.8B"},
    "gemma-3-4b-base":        {"size_b": 4.0, "family": "gemma",   "variant": "base",     "display": "Gemma-3-4B (base)"},
    "gemma-3-4b-instruct":    {"size_b": 4.0, "family": "gemma",   "variant": "instruct", "display": "Gemma-3-4B"},
    "mistral-7b-instruct":    {"size_b": 7.2, "family": "mistral", "variant": "instruct", "display": "Mistral-7B"},
    "qwen-2.5-7b-instruct":   {"size_b": 7.6, "family": "qwen",   "variant": "instruct", "display": "Qwen-2.5-7B"},
    # ablation-only models (pilot data)
    "qwen-2.5-3b-base":       {"size_b": 3.1, "family": "qwen",   "variant": "base",     "display": "Qwen-2.5-3B (base)"},
    "qwen-2.5-3b-instruct":   {"size_b": 3.1, "family": "qwen",   "variant": "instruct", "display": "Qwen-2.5-3B"},
}

# Models in all primary tables (accuracy, robustness, calibration, efficiency)
PRIMARY_INSTRUCT = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]

# Models in accuracy + efficiency tables only (marked †); excluded from robustness/calibration.
# Reason: single-token generation (mean_output_tokens=1) makes accuracy usable but VPR too
# low for ECE_verbal; spread values are unreliable across variants.
SUPPLEMENTARY_INSTRUCT = [
    "smollm2-1.7b-instruct",
]

CLF_DATASETS  = ["sst2", "mnli", "ag_news"]
RSN_DATASETS  = ["arc_challenge", "mmlu_pro_reasoning"]
# QA dropped from robustness/calibration tables: multi-variant F1 evaluation is unreliable
# due to verbose-output collapse (instruction_reorder, implicit_framing, fewshot_3).
# Surface_paraphrase accuracy reported separately via build_qa_accuracy_table().
QA_DATASETS   = ["squad2", "triviaqa"]
ALL_DATASETS  = CLF_DATASETS + RSN_DATASETS

# LiveBench Qwen instruct results are anomalous (format mismatch: model generates new
# questions instead of solving puzzles). Marked ‡ in any supplementary table.
LIVEBENCH_QWEN_ANOMALY = {"qwen-2.5-3b-instruct", "qwen-2.5-7b-instruct"}

TASK_MAP = {
    "sst2": "classification", "mnli": "classification", "ag_news": "classification",
    "arc_challenge": "reasoning", "mmlu_pro_reasoning": "reasoning",
    "livebench_reasoning": "reasoning",
    "squad2": "qa", "triviaqa": "qa",
}

DISPLAY_DS = {
    "sst2": "SST-2", "mnli": "MNLI", "ag_news": "AG News",
    "arc_challenge": "ARC-C", "mmlu_pro_reasoning": "MMLU-Pro",
    "squad2": "SQuAD2", "triviaqa": "TriviaQA",
}

PRIMARY_VARIANT = "surface_paraphrase"
VPR_MIN = 0.80   # minimum verbal parse rate to report ECE_verbal


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_summary(results_dir: Path, model: str, ds: str) -> dict | None:
    task = TASK_MAP.get(ds)
    if task is None:
        return None
    p = results_dir / model / task / ds / "summary.json"
    if p.exists():
        return json.load(open(p))
    return None


def pv(summary: dict, variant: str = PRIMARY_VARIANT) -> dict:
    """Return per-variant metrics dict for a given variant."""
    return summary.get("per_variant", {}).get(variant, {})


def spread(summary: dict) -> float:
    """Recompute spread from per_variant data, excluding format_change."""
    pv_all = summary.get("per_variant", {})
    accs = [v["accuracy"] for k, v in pv_all.items()
            if k != "format_change" and "accuracy" in v]
    if len(accs) < 2:
        return float("nan")
    return max(accs) - min(accs)


def fmt(v: float, decimals: int = 3) -> str:
    if math.isnan(v):
        return "—"
    return f"{v:.{decimals}f}"


def write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"  Wrote {path.relative_to(ROOT)}")


def print_table(title: str, headers: list[str], rows: list[list], col_width: int = 9) -> None:
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print(f"{'─'*70}")
    header_row = "  " + "  ".join(str(h).ljust(col_width) for h in headers)
    print(header_row)
    print("  " + "─" * (len(header_row) - 2))
    for row in rows:
        print("  " + "  ".join(str(c).ljust(col_width) for c in row))


# ── Table 1: Accuracy ─────────────────────────────────────────────────────────

def build_accuracy_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    all_models = models + SUPPLEMENTARY_INSTRUCT
    headers = ["model", "size_b", "family", "supplementary"] + [DISPLAY_DS[d] for d in ALL_DATASETS] + ["clf_mean", "rsn_mean"]
    rows = []
    print_rows = []

    for m in all_models:
        meta = MODEL_META[m]
        is_supp = m in SUPPLEMENTARY_INSTRUCT
        accs = []
        for ds in ALL_DATASETS:
            s = load_summary(results_dir, m, ds)
            accs.append(pv(s).get("accuracy", float("nan")) if s else float("nan"))
        clf_mean = np.nanmean(accs[:len(CLF_DATASETS)])
        rsn_mean = np.nanmean(accs[len(CLF_DATASETS):])
        row = [m, meta["size_b"], meta["family"], str(is_supp)] + [fmt(a) for a in accs] + [fmt(clf_mean), fmt(rsn_mean)]
        rows.append(row)
        display = meta["display"] + ("†" if is_supp else "")
        print_rows.append([display, f"{meta['size_b']}B"] + [fmt(a) for a in accs] + [fmt(clf_mean), fmt(rsn_mean)])

    write_csv(out_dir / "accuracy_table.csv", headers, rows)
    print_table("Table 1: Accuracy (surface_paraphrase; † = supplementary only)",
                ["Model", "Size"] + [DISPLAY_DS[d] for d in ALL_DATASETS] + ["CLF↑", "RSN↑"],
                print_rows)


def build_qa_accuracy_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    """Supplementary: surface_paraphrase accuracy for QA datasets only."""
    all_models = models + SUPPLEMENTARY_INSTRUCT
    headers = ["model", "size_b", "family"] + [DISPLAY_DS[d] for d in QA_DATASETS]
    rows = []
    print_rows = []

    for m in all_models:
        meta = MODEL_META[m]
        accs = []
        for ds in QA_DATASETS:
            s = load_summary(results_dir, m, ds)
            accs.append(pv(s).get("accuracy", float("nan")) if s else float("nan"))
        row = [m, meta["size_b"], meta["family"]] + [fmt(a) for a in accs]
        rows.append(row)
        print_rows.append([meta["display"], f"{meta['size_b']}B"] + [fmt(a) for a in accs])

    write_csv(out_dir / "qa_accuracy_table.csv", headers, rows)
    print_table("Table S1: QA Accuracy — surface_paraphrase only (multi-variant spread excluded; see §Limitations)",
                ["Model", "Size"] + [DISPLAY_DS[d] for d in QA_DATASETS],
                print_rows)


# ── Table 2: Robustness spread ────────────────────────────────────────────────

def build_robustness_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    headers = ["model", "size_b", "family"] + [DISPLAY_DS[d] for d in ALL_DATASETS] + ["clf_spread_mean", "rsn_spread_mean"]
    rows = []
    print_rows = []

    for m in models:
        meta = MODEL_META[m]
        spreads = []
        for ds in ALL_DATASETS:
            s = load_summary(results_dir, m, ds)
            spreads.append(spread(s) if s else float("nan"))
        clf_mean = np.nanmean(spreads[:len(CLF_DATASETS)])
        rsn_mean = np.nanmean(spreads[len(CLF_DATASETS):])
        row = [m, meta["size_b"], meta["family"]] + [fmt(sp) for sp in spreads] + [fmt(clf_mean), fmt(rsn_mean)]
        rows.append(row)
        print_rows.append([meta["display"], f"{meta['size_b']}B"] + [fmt(sp) for sp in spreads] + [fmt(clf_mean), fmt(rsn_mean)])

    write_csv(out_dir / "robustness_table.csv", headers, rows)
    print_table("Table 2: Robustness Spread (excl. format_change; lower = more robust)",
                ["Model", "Size"] + [DISPLAY_DS[d] for d in ALL_DATASETS] + ["CLF↓", "RSN↓"],
                print_rows)

    # Spearman correlation note
    from scipy.stats import spearmanr
    sizes = [MODEL_META[m]["size_b"] for m in models]
    clf_means = []
    rsn_means = []
    for m in models:
        sp_vals = [spread(load_summary(results_dir, m, ds)) if load_summary(results_dir, m, ds) else float("nan")
                   for ds in ALL_DATASETS]
        clf_means.append(np.nanmean(sp_vals[:len(CLF_DATASETS)]))
        rsn_means.append(np.nanmean(sp_vals[len(CLF_DATASETS):]))
    rho_clf, p_clf = spearmanr(sizes, clf_means)
    rho_rsn, p_rsn = spearmanr(sizes, rsn_means)
    print(f"\n  Spearman ρ(size, clf_spread) = {rho_clf:+.3f}  p={p_clf:.3f}")
    print(f"  Spearman ρ(size, rsn_spread) = {rho_rsn:+.3f}  p={p_rsn:.3f}")


# ── Table 3: ECE_verbal calibration ──────────────────────────────────────────

def build_calibration_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    primary_ds = [("sst2", "classification"), ("arc_challenge", "reasoning")]
    col_names = []
    for ds, _ in primary_ds:
        col_names += [f"{DISPLAY_DS[ds]}_ece_v", f"{DISPLAY_DS[ds]}_vpr"]

    headers = ["model", "size_b", "family"] + col_names + ["note"]
    rows = []
    print_rows = []

    for m in models:
        meta = MODEL_META[m]
        vals = []
        note_parts = []
        for ds, task in primary_ds:
            s = load_summary(results_dir, m, ds)
            if s is None:
                vals += ["—", "—"]
                continue
            v = pv(s)
            ev = v.get("ece_verbal", float("nan"))
            vpr = v.get("verbal_parse_rate", float("nan"))
            if vpr < VPR_MIN:
                vals += ["—", fmt(vpr)]
                note_parts.append(f"low VPR on {DISPLAY_DS[ds]} ({vpr:.2f})")
            else:
                vals += [fmt(ev), fmt(vpr)]
        note = "; ".join(note_parts) if note_parts else ""
        row = [m, meta["size_b"], meta["family"]] + vals + [note]
        rows.append(row)
        print_rows.append([meta["display"], f"{meta['size_b']}B"] + vals + ([f"({note})"] if note else [""]))

    write_csv(out_dir / "calibration_table.csv", headers, rows)
    print_table("Table 3: ECE_verbal Calibration (surface_paraphrase; — = VPR < 0.80)",
                ["Model", "Size", "SST-2 ECE_v", "VPR", "ARC ECE_v", "VPR", "Note"],
                print_rows, col_width=12)


# ── Table 4: Efficiency ───────────────────────────────────────────────────────

def build_efficiency_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    headers = ["model", "size_b", "family", "supplementary", "tokens_per_sec", "latency_s", "vram_gb"]
    rows = []
    print_rows = []

    for m in models + SUPPLEMENTARY_INSTRUCT:
        meta = MODEL_META[m]
        ef_path = results_dir / m / "efficiency.json"
        if ef_path.exists():
            ef = json.load(open(ef_path))
            tps = ef.get("tokens_per_sec", float("nan"))
            lat = ef.get("mean_latency_s", float("nan"))
            vram = ef.get("vram_gb", float("nan"))
        else:
            tps = lat = vram = float("nan")
        is_supp = m in SUPPLEMENTARY_INSTRUCT
        row = [m, meta["size_b"], meta["family"], str(is_supp), fmt(tps, 1), fmt(lat, 3), fmt(vram, 2)]
        rows.append(row)
        vram_str = fmt(vram, 1) + " GB" if not math.isnan(vram) else "—"
        display = meta["display"] + ("†" if is_supp else "")
        print_rows.append([display, f"{meta['size_b']}B",
                           f"{fmt(tps,1)} tok/s", fmt(lat, 3)+"s", vram_str])

    write_csv(out_dir / "efficiency_table.csv", headers, rows)
    print_table("Table 4: Efficiency (single-query, batch_size=1)",
                ["Model", "Size", "Tokens/sec↑", "Latency↓", "VRAM"],
                print_rows)


# ── Table 5: format_change CoT-catastrophe ───────────────────────────────────

def build_format_change_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    rsn_ds = ["arc_challenge", "mmlu_pro_reasoning"]
    col_names = []
    for ds in rsn_ds:
        col_names += [f"{DISPLAY_DS[ds]}_normal", f"{DISPLAY_DS[ds]}_fc", f"{DISPLAY_DS[ds]}_drop"]

    headers = ["model"] + col_names
    rows = []
    print_rows = []

    for m in models:
        meta = MODEL_META[m]
        vals = []
        print_vals = []
        for ds in rsn_ds:
            task = TASK_MAP[ds]
            s = load_summary(results_dir, m, ds)
            if s is None:
                vals += ["—", "—", "—"]
                print_vals += ["—", "—", "—"]
                continue
            pv_all = s.get("per_variant", {})
            fc_acc = pv_all.get("format_change", {}).get("accuracy", float("nan"))
            other_accs = [pv_all[v]["accuracy"] for v in pv_all if v != "format_change"
                          and "accuracy" in pv_all[v]]
            normal_mean = float(np.mean(other_accs)) if other_accs else float("nan")
            drop = fc_acc - normal_mean
            vals += [fmt(normal_mean), fmt(fc_acc), fmt(drop)]
            print_vals += [fmt(normal_mean), fmt(fc_acc), f"{drop:+.3f}"]
        rows.append([m] + vals)
        print_rows.append([meta["display"]] + print_vals)

    write_csv(out_dir / "format_change_table.csv", headers, rows)
    print_table("Table 5: format_change CoT-Catastrophe (reasoning tasks)",
                ["Model", "ARC normal", "ARC fc", "ARC Δ", "MMLU normal", "MMLU fc", "MMLU Δ"],
                print_rows)


# ── Table 6: Base vs instruct ablation ───────────────────────────────────────

def build_ablation_table(results_dir: Path, out_dir: Path,
                         pilot_dir: Path | None = None) -> None:
    pairs = [
        ("llama-3.2-3b-base",  "llama-3.2-3b-instruct",  "llama",  results_dir),
        ("gemma-3-4b-base",    "gemma-3-4b-instruct",     "gemma",  results_dir),
        ("qwen-2.5-3b-base",   "qwen-2.5-3b-instruct",   "qwen",   pilot_dir or results_dir),
    ]

    ablation_ds = ["sst2", "mnli", "ag_news", "arc_challenge", "mmlu_pro_reasoning"]

    headers = ["family", "variant", "dataset", "accuracy", "ece_verbal", "vpr", "spread"]
    rows = []
    print_rows = []

    for base_m, inst_m, fam, rdir in pairs:
        for ds in ablation_ds:
            for m, var in [(base_m, "base"), (inst_m, "instruct")]:
                s = load_summary(rdir, m, ds)
                if s is None:
                    continue
                v = pv(s)
                acc  = v.get("accuracy", float("nan"))
                ev   = v.get("ece_verbal", float("nan"))
                vpr_ = v.get("verbal_parse_rate", float("nan"))
                sp   = spread(s)
                ev_str = fmt(ev) if vpr_ >= VPR_MIN else "—"
                rows.append([fam, var, ds, fmt(acc), ev_str, fmt(vpr_), fmt(sp)])
                print_rows.append([fam, var, DISPLAY_DS.get(ds, ds), fmt(acc), ev_str, fmt(vpr_), fmt(sp)])

    write_csv(out_dir / "ablation_table.csv", headers, rows)
    print_table("Table 6: Base vs. Instruct Ablation",
                ["Family", "Variant", "Dataset", "Acc↑", "ECE_v↓", "VPR", "Spread↓"],
                print_rows, col_width=11)


# ── Table 7: Full per-variant accuracy (appendix) ────────────────────────────

def build_per_variant_table(results_dir: Path, out_dir: Path, models: list[str]) -> None:
    variants = ["surface_paraphrase", "instruction_reorder", "fewshot_3",
                "format_change", "implicit_framing"]
    short = {"surface_paraphrase": "surf", "instruction_reorder": "instr_r",
             "fewshot_3": "few3", "format_change": "fmt_chg", "implicit_framing": "impl"}

    headers = ["model", "dataset"] + [short[v] for v in variants] + ["spread"]
    rows = []

    for m in models:
        for ds in ALL_DATASETS:
            s = load_summary(results_dir, m, ds)
            if s is None:
                continue
            pv_all = s.get("per_variant", {})
            accs = [fmt(pv_all.get(v, {}).get("accuracy", float("nan"))) for v in variants]
            sp = spread(s)
            rows.append([m, ds] + accs + [fmt(sp)])

    write_csv(out_dir / "per_variant_table.csv", headers, rows)
    print(f"\n  Wrote results/tables/per_variant_table.csv  ({len(rows)} rows)")


# ── Exclusion note ────────────────────────────────────────────────────────────

def print_exclusions() -> None:
    if SUPPLEMENTARY_INSTRUCT:
        print("\n  SUPPLEMENTARY (accuracy + efficiency only; excluded from robustness/calibration):")
        for m in SUPPLEMENTARY_INSTRUCT:
            print(f"    {m}†: single-token generation; accuracy usable, VPR too low for calibration")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results" / "full"),
                   help="Path to results directory")
    p.add_argument("--pilot", default=str(ROOT / "results" / "pilot"),
                   help="Path to pilot results (for ablation pairs not in full suite)")
    p.add_argument("--out", default=str(ROOT / "results" / "tables"),
                   help="Output directory for tables")
    p.add_argument("--models", nargs="+", default=PRIMARY_INSTRUCT,
                   help="Model IDs to include in primary tables")
    p.add_argument("--include-base", action="store_true",
                   help="Include base models in primary tables")
    p.add_argument("--latex", action="store_true",
                   help="Also write LaTeX .tex table files")
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results)
    pilot_dir   = Path(args.pilot)
    out_dir     = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = args.models
    if args.include_base:
        models = [m for m in MODEL_META if MODEL_META[m]["variant"] == "base"] + models

    print(f"\nBuilding tables from: {results_dir}")
    print(f"Models: {models}")
    print_exclusions()

    build_accuracy_table(results_dir, out_dir, models)
    build_qa_accuracy_table(results_dir, out_dir, models)
    build_robustness_table(results_dir, out_dir, models)
    build_calibration_table(results_dir, out_dir, models)
    build_efficiency_table(results_dir, out_dir, models)
    build_format_change_table(results_dir, out_dir, models)
    build_ablation_table(results_dir, out_dir, pilot_dir)
    build_per_variant_table(results_dir, out_dir, models)

    if args.latex:
        _write_latex_tables(out_dir)

    print(f"\nAll tables written to {out_dir}\n")


def _write_latex_tables(out_dir: Path) -> None:
    """Convert CSV tables to simple LaTeX tabular environments."""
    for csv_path in sorted(out_dir.glob("*.csv")):
        tex_path = csv_path.with_suffix(".tex")
        with open(csv_path) as f:
            reader = csv.reader(f)
            headers = next(reader)
            rows = list(reader)

        n_cols = len(headers)
        col_spec = "l" + "r" * (n_cols - 1)

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            " & ".join(f"\\textbf{{{h}}}" for h in headers) + r" \\",
            r"\midrule",
        ]
        for row in rows:
            lines.append(" & ".join(row) + r" \\")
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{TODO: caption for {csv_path.stem}}}",
            rf"\label{{tab:{csv_path.stem}}}",
            r"\end{table}",
        ]
        tex_path.write_text("\n".join(lines))
        print(f"  Wrote {tex_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
