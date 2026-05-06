"""
scripts/build_observation_figures.py

Produces the five paper figures for the Five Reliability Diagnostics paper.
Reads from the CSVs emitted by scripts/build_observations.py, plus the raw
results/full/ and results/full_unnormalized_backup/ for per-cell detail.

Outputs (PDF + PNG) to results/figures/:
  fig1_normalization_scatter.{pdf,png}     — Diagnostic 1
  fig2_mmlu_pro_paired_bars.{pdf,png}      — Diagnostic 2
  fig3_vpr_heatmap.{pdf,png}               — Diagnostic 3
  fig4_format_change_catastrophe.{pdf,png} — Diagnostic 4
  fig5_robustness_vs_size.{pdf,png}        — Diagnostic 5

Run: python3 scripts/build_observation_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

PRIMARY_INSTRUCT = [
    "llama-3.2-3b-instruct",
    "phi-4-mini-instruct",
    "gemma-3-4b-instruct",
    "mistral-7b-instruct",
    "qwen-2.5-7b-instruct",
]
DISPLAY = {
    "llama-3.2-3b-instruct": "Llama-3.2-3B",
    "phi-4-mini-instruct": "Phi-4-mini",
    "gemma-3-4b-instruct": "Gemma-3-4B",
    "mistral-7b-instruct": "Mistral-7B",
    "qwen-2.5-7b-instruct": "Qwen-2.5-7B",
    "llama-3.2-1b-instruct": "Llama-3.2-1B",
    "gemma-3-1b-instruct": "Gemma-3-1B",
    "smollm2-1.7b-instruct": "SmolLM2-1.7B",
    "qwen-2.5-3b-instruct": "Qwen-2.5-3B",
    "deepseek-r1-distill-qwen-7b": "DeepSeek-R1-7B",
}

FAMILY_COLOR = {
    "llama": "#4c72b0",
    "phi": "#dd8452",
    "gemma": "#55a467",
    "mistral": "#c44e52",
    "qwen": "#8172b2",
    "smollm": "#937860",
    "deepseek": "#da8bc3",
}

VARIANT_COLOR = {
    "surface_paraphrase": "#4c72b0",
    "instruction_reorder": "#dd8452",
    "fewshot_3": "#55a467",
    "format_change": "#c44e52",
    "implicit_framing": "#8172b2",
}

VARIANT_SHORT = {
    "surface_paraphrase": "surf",
    "instruction_reorder": "instr_r",
    "fewshot_3": "fewshot_3",
    "format_change": "fmt_chg",
    "implicit_framing": "impl",
}

DS_SHORT = {
    "sst2": "SST-2",
    "mnli": "MNLI",
    "ag_news": "AG News",
    "arc_challenge": "ARC-C",
    "mmlu_pro_reasoning": "MMLU-Pro",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def save_both(fig, stem: str) -> None:
    """Save the figure as PDF (main) and PNG (preview)."""
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=150)
    print(f"  Saved {stem}.{{pdf,png}}")


# ────────────────────────────────────────────────────────────────────────────
# Figure 1 — Normalization scatter (Diagnostic 1)
# ────────────────────────────────────────────────────────────────────────────

def fig1_normalization_scatter() -> None:
    df = pd.read_csv(TABLES / "normalization_shifts.csv")
    fig, ax = plt.subplots(figsize=(5.2, 5.0))

    # y = x diagonal reference
    lims = [0, 1]
    ax.plot(lims, lims, ls="--", color="#999", lw=0.8, zorder=0, label=None)

    # Scatter colored by variant
    for v, color in VARIANT_COLOR.items():
        sub = df[df.variant == v]
        ax.scatter(sub.ece_token_unnormalized, sub.ece_token_normalized,
                   s=28, alpha=0.75, color=color,
                   edgecolor="white", linewidth=0.5,
                   label=VARIANT_SHORT[v])

    # Annotate the three extreme cells
    top = df.nlargest(3, "abs_delta")
    for _, r in top.iterrows():
        label = f"{DISPLAY.get(r.model, r.model)}\n{DS_SHORT.get(r.dataset, r.dataset)} / {VARIANT_SHORT.get(r.variant, r.variant)}"
        ax.annotate(label,
                    xy=(r.ece_token_unnormalized, r.ece_token_normalized),
                    xytext=(r.ece_token_unnormalized - 0.25, r.ece_token_normalized + 0.12),
                    fontsize=7, ha="left",
                    arrowprops=dict(arrowstyle="->", color="#444", lw=0.6))

    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("ECE_token (unnormalized: raw $P(l^*)$)")
    ax.set_ylabel(r"ECE_token (normalized: $P(l^*)/\sum_{l\in\mathcal{L}} P(l)$)")
    ax.set_title("ECE_token per cell: raw $P(l^*)$ vs label-set normalised\n(125 cells: 5 primary models × 5 datasets × 5 variants)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2)
    ax.grid(alpha=0.25, linewidth=0.5)
    save_both(fig, "fig1_normalization_scatter")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 2 — MMLU-Pro paired bars (Diagnostic 2)
# ────────────────────────────────────────────────────────────────────────────

def fig2_mmlu_pro_paired_bars() -> None:
    """Signed overconfidence on MMLU-Pro (decimal_01 phrasing).

    Per primary model, bars of mean(conf_verbal), empirical accuracy, and
    mean(conf_token) on the same rows (restricted to VPR ≥ 0.80 cells then
    averaged across variants).  The gap from accuracy is the signed
    overconfidence magnitude; the reviewer-corrected reading of D2.
    """
    df = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    D2_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
    df = df[(df.phrasing == "decimal_01") & (df.vpr >= 0.80) &
            (df.variant.isin(D2_VARIANTS))].copy()
    agg = (df.groupby("model")
             .agg(mean_conf_verbal=("mean_conf_verbal", "mean"),
                  accuracy=("accuracy_on_verbal", "mean"),
                  mean_conf_token=("mean_conf_token_paired", "mean"),
                  overconf_vs_acc=("overconf_vs_acc", "mean"),
                  overconf_vs_token=("overconf_vs_token", "mean"),
                  n_var=("variant", "count"))
             .reindex(PRIMARY_INSTRUCT).reset_index())

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(agg))
    width = 0.26

    ax.bar(x - width, agg.mean_conf_verbal, width,
           label="mean verbal confidence", color="#c44e52",
           edgecolor="white", linewidth=0.5)
    ax.bar(x, agg.accuracy, width,
           label="accuracy", color="#333333",
           edgecolor="white", linewidth=0.5)
    ax.bar(x + width, agg.mean_conf_token, width,
           label="mean token P($l^*$)", color="#4c72b0",
           edgecolor="white", linewidth=0.5)

    for i, r in agg.iterrows():
        y_top = max(r.mean_conf_verbal, r.accuracy, r.mean_conf_token)
        ax.text(i, y_top + 0.03,
                f"verbal−acc = {r.overconf_vs_acc:+.2f}\n"
                f"verbal−tok = {r.overconf_vs_token:+.2f}",
                ha="center", va="bottom", fontsize=7.5, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in agg.model], rotation=0)
    ax.set_ylabel("Mean value on MMLU-Pro (VPR≥0.80 variants)")
    ax.set_ylim(0, max(agg.mean_conf_verbal.max(), 1.0) + 0.2)
    ax.set_title("MMLU-Pro: mean verbal confidence vs accuracy vs mean token confidence\n"
                 "(per primary model, decimal_01 phrasing, D2 variants passing VPR≥0.80)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=3)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    save_both(fig, "fig2_mmlu_pro_paired_bars")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure A2 (appendix) — reliability diagrams, verbal vs token (Diagnostic 2)
# ────────────────────────────────────────────────────────────────────────────

def figA2_reliability_diagrams() -> None:
    """5-panel reliability diagram, one per primary model, MMLU-Pro decimal_01.

    Each panel overlays the verbal curve and the token curve against the
    diagonal; a curve above the diagonal is overconfident at that bin.
    Pools all variants that pass VPR ≥ 0.80 for the model.
    """
    sig = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    D2_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
    valid = sig[(sig.phrasing == "decimal_01") & (sig.vpr >= 0.80) &
                (sig.variant.isin(D2_VARIANTS))][["model", "variant"]]
    bins = pd.read_csv(TABLES / "mmlu_pro_reliability_bins.csv")
    bins = bins[bins.phrasing == "decimal_01"].merge(valid, on=["model", "variant"])

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.0), sharey=True)
    for ax, model in zip(axes, PRIMARY_INSTRUCT):
        # Pool bins across variants by re-weighting by bin n
        sub = bins[bins.model == model]
        for kind, color in (("verbal", "#c44e52"), ("token", "#4c72b0")):
            s = sub[sub.conf_kind == kind].dropna(subset=["mean_conf", "mean_acc"])
            if s.empty:
                continue
            # Weighted pool per bin
            agg = (s.groupby("bin_idx")
                     .apply(lambda g: pd.Series({
                        "mean_conf": np.average(g.mean_conf, weights=g.n),
                        "mean_acc": np.average(g.mean_acc, weights=g.n),
                        "n": g.n.sum(),
                     }))
                     .reset_index()
                     .sort_values("bin_idx"))
            ax.plot(agg.mean_conf, agg.mean_acc, marker="o", ms=4,
                    color=color, lw=1.2, label=kind)
        ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=0.7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(DISPLAY[model], fontsize=9)
        ax.set_xlabel("mean confidence")
        ax.grid(alpha=0.2, linewidth=0.4)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("accuracy in bin")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("MMLU-Pro reliability diagrams per primary model (decimal_01, D2 variants pooled)",
                 fontsize=10, y=1.05)
    save_both(fig, "figA2_reliability_diagrams")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 3 — VPR heatmap, two panels (Diagnostic 3)
# ────────────────────────────────────────────────────────────────────────────

def fig3_vpr_heatmap() -> None:
    df = pd.read_csv(TABLES / "per_variant_vpr.csv")
    df = df[df.model.isin(PRIMARY_INSTRUCT)].copy()
    variants = ["surface_paraphrase", "instruction_reorder", "fewshot_3", "implicit_framing", "format_change"]
    variant_labels = [VARIANT_SHORT[v] for v in variants]

    # Panel A: min VPR across 5 datasets, per (model, variant)
    min_vpr = (df.pivot_table(index="model", columns="variant", values="vpr", aggfunc="min")
                 .reindex(index=PRIMARY_INSTRUCT, columns=variants))

    # Panel B: Mistral-only full dataset × variant grid
    mistral = (df[df.model == "mistral-7b-instruct"]
                 .pivot_table(index="dataset", columns="variant", values="vpr", aggfunc="first")
                 .reindex(columns=variants))
    dataset_order = ["sst2", "mnli", "ag_news", "arc_challenge", "mmlu_pro_reasoning"]
    mistral = mistral.reindex(index=dataset_order)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 3.6),
                                    gridspec_kw={"width_ratios": [1.0, 1.0]})

    imA = axA.imshow(min_vpr.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    axA.set_xticks(range(len(variants)))
    axA.set_xticklabels(variant_labels, rotation=30, ha="right")
    axA.set_yticks(range(len(PRIMARY_INSTRUCT)))
    axA.set_yticklabels([DISPLAY[m] for m in PRIMARY_INSTRUCT])
    axA.set_title("A. Minimum VPR across 5 datasets\n(per model × variant; low = parse failure on at least one dataset)")
    for i in range(min_vpr.shape[0]):
        for j in range(min_vpr.shape[1]):
            v = min_vpr.values[i, j]
            if pd.isna(v):
                continue
            textcolor = "white" if v < 0.35 else "black"
            axA.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=7.5, color=textcolor)

    imB = axB.imshow(mistral.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    axB.set_xticks(range(len(variants)))
    axB.set_xticklabels(variant_labels, rotation=30, ha="right")
    axB.set_yticks(range(len(dataset_order)))
    axB.set_yticklabels([DS_SHORT[d] for d in dataset_order])
    axB.set_title("B. Mistral-7B VPR by dataset × variant\n(surf column fails on all 5 datasets)")
    for i in range(mistral.shape[0]):
        for j in range(mistral.shape[1]):
            v = mistral.values[i, j]
            if pd.isna(v):
                continue
            textcolor = "white" if v < 0.35 else "black"
            axB.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=7.5, color=textcolor)

    cbar = fig.colorbar(imB, ax=[axA, axB], fraction=0.025, pad=0.02, shrink=0.9)
    cbar.set_label("Verbal Parse Rate (VPR)")
    cbar.ax.axhline(0.80, color="black", lw=1.2, ls="--")
    cbar.ax.text(1.5, 0.80, " 0.80 threshold", fontsize=7, va="center")

    save_both(fig, "fig3_vpr_heatmap")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 4 — format_change catastrophe bars (Diagnostic 4)
# ────────────────────────────────────────────────────────────────────────────

def fig4_format_change_catastrophe() -> None:
    df = pd.read_csv(TABLES / "format_change_drops.csv")
    df = df[df.is_primary].copy()
    df["display"] = df.model.map(DISPLAY)
    df = df.set_index("model").loc[PRIMARY_INSTRUCT].reset_index()

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(df))
    width = 0.36

    ax.bar(x - width / 2, df.arc_c_mean_other4_acc, width,
           label="Mean of 4 other variants", color="#4c72b0", edgecolor="white", linewidth=0.5)
    ax.bar(x + width / 2, df.arc_c_format_change_acc, width,
           label="format_change", color="#c44e52", edgecolor="white", linewidth=0.5)

    # Random baseline for 4-choice MCQ
    ax.axhline(0.25, color="#333", ls="--", lw=1.0, alpha=0.7)
    ax.text(len(df) - 0.5, 0.26, "4-choice random baseline (0.25)",
            fontsize=7.5, ha="right", color="#333", style="italic")

    # Annotate relative drop per model
    for i, r in df.iterrows():
        ax.text(i, r.arc_c_mean_other4_acc + 0.02,
                f"{r.drop_pct:.0f}%",
                ha="center", va="bottom", fontsize=8, color="#c44e52",
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in df.model])
    ax.set_ylabel("ARC-Challenge accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("ARC-Challenge accuracy: non-format_change variants vs format_change (first-character scorer)\n"
                 "Primary instruct models (5 families)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)
    save_both(fig, "fig4_format_change_catastrophe")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 5 — Robustness vs size scatter (Diagnostic 5)
# ────────────────────────────────────────────────────────────────────────────

def fig5_robustness_vs_size() -> None:
    spread = pd.read_csv(TABLES / "h3_spread_family.csv")
    ci = pd.read_csv(TABLES / "bootstrap_ci.csv")
    ci_sst = ci[ci.dataset == "sst2"].set_index("model")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    for _, r in spread.iterrows():
        size = r.size_b
        sp = r.sst2
        fam = r.family
        color = FAMILY_COLOR.get(fam, "#777")
        ax.scatter([size], [sp], s=90, color=color, edgecolor="white",
                   linewidth=0.8, zorder=3)
        ax.annotate(DISPLAY.get(r.model, r.model), xy=(size, sp),
                    xytext=(5, 5), textcoords="offset points", fontsize=7.5)

    # Error bars for Phi and Mistral (non-overlapping CIs is the headline)
    for m, size in [("phi-4-mini-instruct", 3.8), ("mistral-7b-instruct", 7.2)]:
        if m in ci_sst.index:
            row = ci_sst.loc[m]
            lo, hi, sp = row.ci_lo, row.ci_hi, row.spread_obs
            ax.errorbar([size], [sp], yerr=[[sp - lo], [hi - sp]],
                        fmt="none", color="black", capsize=3, lw=1.0, zorder=2)

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 7])
    ax.set_xticklabels(["1", "2", "3", "5", "7"])
    ax.set_xlabel("Model size (B parameters, log scale)")
    ax.set_ylabel("SST-2 prompt-perturbation spread (max − min accuracy, 4 variants)")
    ax.set_title("SST-2 prompt-perturbation spread vs model size (10 instruct models, log scale)\n"
                 "Spearman ρ(size, spread) = +0.26, p = 0.47")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.set_axisbelow(True)

    # Family legend
    fam_handles = [mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()
                   if f in spread.family.unique()]
    ax.legend(handles=fam_handles, loc="upper left", frameon=True, framealpha=0.95,
              title="family", ncol=2)

    save_both(fig, "fig5_robustness_vs_size")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    print(f"Writing figures to: {FIGURES}")
    print()
    print("Figure 1 — Normalization scatter (Diagnostic 1)")
    fig1_normalization_scatter()
    print()
    print("Figure 2 — MMLU-Pro signed overconfidence (Diagnostic 2)")
    fig2_mmlu_pro_paired_bars()
    print()
    print("Figure A2 — reliability diagrams (appendix, Diagnostic 2)")
    figA2_reliability_diagrams()
    print()
    print("Figure 3 — VPR heatmap (Diagnostic 3)")
    fig3_vpr_heatmap()
    print()
    print("Figure 4 — format_change catastrophe (Diagnostic 4)")
    fig4_format_change_catastrophe()
    print()
    print("Figure 5 — Robustness vs size (Diagnostic 5)")
    fig5_robustness_vs_size()
    print()
    print("All figures written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
