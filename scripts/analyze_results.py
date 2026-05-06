"""
Analysis script — compute all metrics and generate paper figures.

Loads every summary.json from the results directory, computes aggregate
metrics, and generates four figures for the paper.

Outputs
-------
  results/metrics_summary.csv
      Flat table with one row per (model, task, dataset, prompt_variant).

  results/figures/ece_gap_by_task.pdf  (+ .png)
      Flagship: ECE_gap by task category, primary instruct models only,
      VPR >= 0.80 filter applied per variant.

  results/figures/robustness_vs_size.pdf  (+ .png)
      Spread vs. model size, coloured by model family.
      Primary models as filled markers, supplementary as hollow.

  results/figures/pareto.pdf  (+ .png)
      Accuracy vs. tokens/sec, primary models labelled,
      supplementary models shown as small unlabelled points.

  results/figures/format_change_catastrophe.pdf  (+ .png)
      Normal vs. format_change accuracy on ARC-Challenge.
      Documents CoT-catastrophe across all 5 primary instruct models.

Usage
-----
    python scripts/analyze_results.py
    python scripts/analyze_results.py --results-dir results/pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "full"
FIGURES_DIR = ROOT / "results" / "figures"

# ── Model registry ─────────────────────────────────────────────────────────

PRIMARY_INSTRUCT = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]

SUPPLEMENTARY_INSTRUCT = [
    "llama-3.2-1b-instruct",
    "gemma-3-1b-instruct",
    "smollm2-1.7b-instruct",
    "qwen-2.5-3b-instruct",
    "deepseek-r1-distill-qwen-7b",
]

MODEL_LABELS = {
    "llama-3.2-3b-instruct":        "Llama-3B",
    "phi-4-mini-instruct":          "Phi-4-mini",
    "gemma-3-4b-instruct":          "Gemma-4B",
    "mistral-7b-instruct":          "Mistral-7B",
    "qwen-2.5-7b-instruct":         "Qwen-7B",
    "llama-3.2-1b-instruct":        "Llama-1B",
    "gemma-3-1b-instruct":          "Gemma-1B",
    "smollm2-1.7b-instruct":        "SmolLM2-1.7B",
    "qwen-2.5-3b-instruct":         "Qwen-3B",
    "deepseek-r1-distill-qwen-7b":  "DeepSeek-R1-7B",
}

FAMILY_COLORS = {
    "llama":    "#1f77b4",   # blue
    "phi":      "#d62728",   # red
    "gemma":    "#2ca02c",   # green
    "mistral":  "#ff7f0e",   # orange
    "qwen":     "#9467bd",   # purple
    "smollm":   "#8c564b",   # brown
    "deepseek": "#7f7f7f",   # grey
}

MODEL_FAMILY = {
    "llama-3.2-3b-instruct":        "llama",
    "phi-4-mini-instruct":          "phi",
    "gemma-3-4b-instruct":          "gemma",
    "mistral-7b-instruct":          "mistral",
    "qwen-2.5-7b-instruct":         "qwen",
    "llama-3.2-1b-instruct":        "llama",
    "gemma-3-1b-instruct":          "gemma",
    "smollm2-1.7b-instruct":        "smollm",
    "qwen-2.5-3b-instruct":         "qwen",
    "deepseek-r1-distill-qwen-7b":  "deepseek",
}

VPR_THRESHOLD = 0.80
EXCLUDE_VARIANTS = {"format_change"}

# ── Data loading ───────────────────────────────────────────────────────────

def load_all_summaries(results_dir: Path) -> list[dict]:
    rows = []
    for summary_file in results_dir.rglob("summary.json"):
        with open(summary_file) as f:
            data = json.load(f)
        model   = data.get("model",   summary_file.parts[-4])
        task    = data.get("task",    summary_file.parts[-3])
        dataset = data.get("dataset", summary_file.parts[-2])
        pv_data = data.get("per_variant", {})

        # Recompute spread excluding format_change
        accs_excl = [v["accuracy"] for k, v in pv_data.items()
                     if k not in EXCLUDE_VARIANTS and "accuracy" in v]
        computed_spread = (max(accs_excl) - min(accs_excl)) if len(accs_excl) >= 2 else float("nan")

        for variant_id, metrics in pv_data.items():
            vpr = metrics.get("verbal_parse_rate", 0)
            rows.append({
                "model":             model,
                "task":              task,
                "dataset":           dataset,
                "variant":           variant_id,
                "accuracy":          metrics.get("accuracy"),
                "ece_token":         metrics.get("ece_token"),
                # ECE_verbal set to NaN where VPR < threshold
                "ece_verbal":        metrics.get("ece_verbal") if vpr >= VPR_THRESHOLD else float("nan"),
                # ECE_gap set to NaN where VPR < threshold
                "ece_gap":           metrics.get("ece_gap")    if vpr >= VPR_THRESHOLD else float("nan"),
                "verbal_parse_rate": vpr,
                "n_examples":        metrics.get("n_examples"),
                "spread":            computed_spread,
                "family":            MODEL_FAMILY.get(model, "other"),
                "is_primary":        model in PRIMARY_INSTRUCT,
            })
    return rows


def load_efficiency(results_dir: Path) -> dict[str, dict]:
    efficiency = {}
    for eff_file in results_dir.rglob("efficiency.json"):
        with open(eff_file) as f:
            data = json.load(f)
        model = data.get("model", eff_file.parent.name)
        efficiency[model] = data
    return efficiency


# ── Figure 1: ECE_gap by task ──────────────────────────────────────────────

def plot_ece_gap_by_task(df: pd.DataFrame, out_dir: Path):
    """
    Flagship plot: mean ECE_gap per model × task category.
    Primary instruct models only. format_change excluded. VPR >= 0.80 applied.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = df[
        (df["model"].isin(PRIMARY_INSTRUCT)) &
        (df["variant"] != "format_change") &
        (df["task"].isin(["classification", "reasoning"]))
    ].copy()

    gap_df = (
        plot_df.groupby(["model", "task"])["ece_gap"]
        .mean()
        .reset_index()
        .pivot(index="model", columns="task", values="ece_gap")
    )

    # Order models by size
    ordered = [m for m in PRIMARY_INSTRUCT if m in gap_df.index]
    gap_df = gap_df.loc[ordered]
    labels = [MODEL_LABELS.get(m, m) for m in ordered]

    tasks = ["classification", "reasoning"]
    x = np.arange(len(ordered))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_clf = ax.bar(x - width / 2,
                      [gap_df.loc[m, "classification"] for m in ordered],
                      width, label="Classification", color="#4878cf", alpha=0.85)
    bars_rsn = ax.bar(x + width / 2,
                      [gap_df.loc[m, "reasoning"] for m in ordered],
                      width, label="Reasoning", color="#d65f5f", alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean ECE_gap  (ECE_verbal − ECE_token)", fontsize=11)
    ax.set_title(
        "Calibration Gap by Task Category\n"
        "Positive = verbal overconfident; Negative = verbal underconfident\n"
        "(VPR ≥ 0.80; format_change excluded; Mistral partial where noted)",
        fontsize=10
    )
    ax.legend(fontsize=10)
    ax.set_ylim(-0.25, 0.45)

    # Annotate Mistral as partial
    mistral_idx = ordered.index("mistral-7b-instruct") if "mistral-7b-instruct" in ordered else None
    if mistral_idx is not None:
        ax.annotate("†", (mistral_idx, ax.get_ylim()[0] + 0.01), fontsize=12,
                    ha="center", color="gray")

    ax.text(0.99, 0.02, "† Mistral: 2–3 valid variants (surface_paraphrase VPR < 0.05)",
            transform=ax.transAxes, fontsize=8, ha="right", color="gray")

    plt.tight_layout()
    _save(out_dir, "ece_gap_by_task")


# ── Figure 2: Robustness vs size ──────────────────────────────────────────

def plot_robustness_vs_size(df: pd.DataFrame, model_sizes: dict[str, float], out_dir: Path):
    """
    Spread vs. model size. Coloured by family.
    Primary: filled markers, labelled. Supplementary: hollow markers, unlabelled.
    """
    all_models = PRIMARY_INSTRUCT + SUPPLEMENTARY_INSTRUCT

    spread_df = (
        df[df["model"].isin(all_models) & df["task"].isin(["classification", "reasoning"])]
        .groupby(["model", "task"])["spread"]
        .mean()
        .reset_index()
    )
    spread_df["size_b"]     = spread_df["model"].map(model_sizes)
    spread_df["family"]     = spread_df["model"].map(MODEL_FAMILY)
    spread_df["is_primary"] = spread_df["model"].isin(PRIMARY_INSTRUCT)
    spread_df["label"]      = spread_df["model"].map(MODEL_LABELS)

    fig, ax = plt.subplots(figsize=(9, 5))

    task_markers = {"classification": "o", "reasoning": "s"}

    for _, row in spread_df.iterrows():
        color  = FAMILY_COLORS.get(row["family"], "#aaaaaa")
        marker = task_markers.get(row["task"], "o")
        if row["is_primary"]:
            ax.scatter(row["size_b"], row["spread"], c=color, marker=marker,
                       s=90, zorder=3, edgecolors="black", linewidths=0.5)
            ax.annotate(row["label"], (row["size_b"], row["spread"]),
                        fontsize=7, ha="left", va="bottom",
                        xytext=(4, 3), textcoords="offset points")
        else:
            ax.scatter(row["size_b"], row["spread"], c="none", marker=marker,
                       s=60, zorder=2, edgecolors=color, linewidths=1.2, alpha=0.6)

    # Family legend
    family_patches = [
        mpatches.Patch(color=c, label=f.capitalize())
        for f, c in FAMILY_COLORS.items()
        if f in spread_df["family"].values
    ]
    task_legend = [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=7, label="Classification"),
        plt.Line2D([0], [0], marker="s", color="gray", linestyle="None", markersize=7, label="Reasoning"),
        plt.Line2D([0], [0], marker="o", color="none", markeredgecolor="gray",
                   linestyle="None", markersize=7, label="Supplementary (hollow)"),
    ]
    legend1 = ax.legend(handles=family_patches, title="Family", fontsize=8,
                        loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.add_artist(legend1)
    ax.legend(handles=task_legend, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 0.45))

    ax.set_xlabel("Model size (B parameters)", fontsize=11)
    ax.set_ylabel("Mean spread (max − min accuracy across prompt variants)", fontsize=11)
    ax.set_title(
        "Prompt Robustness vs. Model Size\n"
        "Coloured by family — lower spread = more robust",
        fontsize=10
    )
    ax.set_xlim(0, 8.5)
    ax.set_ylim(-0.02, 0.85)
    plt.tight_layout()
    _save(out_dir, "robustness_vs_size")


# ── Figure 3: Pareto ──────────────────────────────────────────────────────

def plot_pareto(df: pd.DataFrame, efficiency: dict[str, dict], out_dir: Path):
    """
    Accuracy vs. tokens/sec. Primary models labelled; supplementary shown small.
    """
    all_models = PRIMARY_INSTRUCT + SUPPLEMENTARY_INSTRUCT

    acc_df = (
        df[df["model"].isin(all_models) & df["task"].isin(["classification", "reasoning"])]
        .groupby(["model", "task"])["accuracy"]
        .mean()
        .reset_index()
    )
    tps_map = {m: e.get("tokens_per_sec", 0) for m, e in efficiency.items()}
    acc_df["tokens_per_sec"] = acc_df["model"].map(tps_map)
    acc_df["family"]         = acc_df["model"].map(MODEL_FAMILY)
    acc_df["is_primary"]     = acc_df["model"].isin(PRIMARY_INSTRUCT)
    acc_df["label"]          = acc_df["model"].map(MODEL_LABELS)

    task_markers = {"classification": "o", "reasoning": "s"}

    fig, ax = plt.subplots(figsize=(9, 5))

    for _, row in acc_df.iterrows():
        if row["tokens_per_sec"] == 0:
            continue
        color  = FAMILY_COLORS.get(row["family"], "#aaaaaa")
        marker = task_markers.get(row["task"], "o")
        if row["is_primary"]:
            ax.scatter(row["tokens_per_sec"], row["accuracy"], c=color, marker=marker,
                       s=90, zorder=3, edgecolors="black", linewidths=0.5)
            ax.annotate(row["label"], (row["tokens_per_sec"], row["accuracy"]),
                        fontsize=7, ha="left", va="bottom",
                        xytext=(4, 3), textcoords="offset points")
        else:
            ax.scatter(row["tokens_per_sec"], row["accuracy"], c="none", marker=marker,
                       s=50, zorder=2, edgecolors=color, linewidths=1.0, alpha=0.5)

    family_patches = [
        mpatches.Patch(color=c, label=f.capitalize())
        for f, c in FAMILY_COLORS.items()
        if f in acc_df["family"].values
    ]
    task_legend = [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=7, label="Classification"),
        plt.Line2D([0], [0], marker="s", color="gray", linestyle="None", markersize=7, label="Reasoning"),
    ]
    legend1 = ax.legend(handles=family_patches, title="Family", fontsize=8,
                        loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.add_artist(legend1)
    ax.legend(handles=task_legend, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 0.45))

    ax.set_xlabel("Throughput (tokens/sec)", fontsize=11)
    ax.set_ylabel("Mean accuracy", fontsize=11)
    ax.set_title(
        "Accuracy vs. Efficiency Pareto Frontier\n"
        "Primary models labelled; supplementary shown hollow",
        fontsize=10
    )
    plt.tight_layout()
    _save(out_dir, "pareto")


# ── Figure 4: format_change CoT-catastrophe ───────────────────────────────

def plot_format_change(results_dir: Path, out_dir: Path):
    """
    Normal (surface_paraphrase) vs. format_change accuracy on ARC-Challenge.
    Primary instruct models only.
    """
    data_points = {}
    for model in PRIMARY_INSTRUCT:
        fp = results_dir / model / "reasoning" / "arc_challenge" / "summary.json"
        if not fp.exists():
            continue
        with open(fp) as f:
            data = json.load(f)
        pv = data.get("per_variant", {})
        surf = pv.get("surface_paraphrase", {}).get("accuracy")
        fmt  = pv.get("format_change",       {}).get("accuracy")
        if surf is not None and fmt is not None:
            data_points[model] = {"normal": surf, "format_change": fmt,
                                  "drop": surf - fmt, "drop_pct": (surf - fmt) / surf * 100}

    ordered = [m for m in PRIMARY_INSTRUCT if m in data_points]
    labels  = [MODEL_LABELS.get(m, m) for m in ordered]
    normal  = [data_points[m]["normal"]        for m in ordered]
    fc      = [data_points[m]["format_change"] for m in ordered]
    drops   = [data_points[m]["drop_pct"]      for m in ordered]

    x = np.arange(len(ordered))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_n = ax.bar(x - width / 2, normal, width, label="Normal (surface_paraphrase)",
                    color="#4878cf", alpha=0.85)
    bars_f = ax.bar(x + width / 2, fc,     width, label="format_change (CoT elicited)",
                    color="#d65f5f", alpha=0.85)

    # Annotate drop %
    for i, (xi, drop) in enumerate(zip(x, drops)):
        ax.annotate(f"−{drop:.0f}%", (xi, max(normal[i], fc[i]) + 0.02),
                    ha="center", fontsize=9, color="black", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Accuracy on ARC-Challenge", fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_title(
        "CoT-Catastrophe: format_change Prompt on ARC-Challenge\n"
        "Requesting chain-of-thought output with single-letter evaluator causes universal collapse",
        fontsize=10
    )
    ax.legend(fontsize=10)
    ax.axhline(0.25, color="gray", linewidth=0.8, linestyle=":", alpha=0.6)
    ax.text(len(ordered) - 0.5, 0.26, "random (4-class)", fontsize=8, color="gray")

    plt.tight_layout()
    _save(out_dir, "format_change_catastrophe")


# ── Helpers ────────────────────────────────────────────────────────────────

def _save(out_dir: Path, name: str):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{name}.pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(str(pdf_path).replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"  Saved: {pdf_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--out-dir",     default=str(ROOT / "results"))
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    rows = load_all_summaries(results_dir)
    if not rows:
        print("No summary.json files found.")
        return

    df = pd.DataFrame(rows)
    print(f"  {len(df)} rows  |  {df['model'].nunique()} models  |  "
          f"{df['task'].nunique()} tasks  |  {df['dataset'].nunique()} datasets")

    efficiency = load_efficiency(results_dir)
    model_sizes = {row["model"]: 0.0 for row in rows}
    for eff_model, eff_data in efficiency.items():
        model_sizes[eff_model] = eff_data.get("size_b", 0.0)

    # Save flat CSV
    csv_path = out_dir / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    print("\nGenerating figures...")
    plot_ece_gap_by_task(df, out_dir)
    plot_robustness_vs_size(df, model_sizes, out_dir)
    if efficiency:
        plot_pareto(df, efficiency, out_dir)
    plot_format_change(results_dir, out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
