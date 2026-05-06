"""
scripts/build_observation_figures_v2.py

Modernised variant of build_observation_figures.py.  Keeps all the original
science (same source CSVs, same selection logic) but redesigns the visuals:

  * Tableau-10 palette, colour-blind safer
  * Clean spines (top/right off), light grid only
  * Single bold claim + muted subtitle instead of multi-line titles
  * Resolved annotation overlap in Fig 1 and Fig 2
  * Perceptually-uniform heatmap (rocket_r) with failure-cell outlines
  * Dominant dashed baseline + drop arrows in Fig 4
  * Regression line, fixed log-axis ticks, and label repel in Fig 5
  * Shared outside legend and thicker reliability curves in Fig A2

Outputs *_v2 siblings alongside the originals so both sets stay on disk.

Run: python3 scripts/build_observation_figures_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

# Tableau-10 palette (modern, widely used in Observable/Vega)
T10 = {
    "blue":   "#4E79A7",
    "orange": "#F28E2B",
    "green":  "#59A14F",
    "red":    "#E15759",
    "teal":   "#76B7B2",
    "purple": "#B07AA1",
    "gold":   "#EDC948",
    "pink":   "#FF9DA7",
    "brown":  "#9C755F",
    "gray":   "#BAB0AC",
}

VARIANT_COLOR = {
    "surface_paraphrase":  T10["blue"],
    "instruction_reorder": T10["orange"],
    "fewshot_3":           T10["green"],
    "implicit_framing":    T10["purple"],
    "format_change":       T10["red"],
}

FAMILY_COLOR = {
    "llama":    T10["blue"],
    "phi":      T10["orange"],
    "gemma":    T10["green"],
    "mistral":  T10["red"],
    "qwen":     T10["purple"],
    "smollm":   T10["brown"],
    "deepseek": T10["pink"],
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

INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e4e4e4"


def set_modern_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 18,
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": INK,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_subtitle(ax, subtitle: str, y: float = 1.02) -> None:
    """Place a muted subtitle below the (bold) title."""
    ax.text(0.0, y, subtitle, transform=ax.transAxes,
            fontsize=8.8, color=MUTED, ha="left", va="bottom")


def save_both(fig, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=200)
    print(f"  Saved {stem}.{{pdf,png}}")


# ────────────────────────────────────────────────────────────────────────────
# Figure 1 — Normalization scatter
# ────────────────────────────────────────────────────────────────────────────

def fig1_normalization_scatter() -> None:
    df = pd.read_csv(TABLES / "normalization_shifts.csv")
    fig, ax = plt.subplots(figsize=(6.2, 5.6))

    # Identity line — darker, mid-weight
    ax.plot([0, 1], [0, 1], ls="--", color="#3a3a3a", lw=1.0, zorder=0)

    # Shade the below-diagonal region lightly to convey the takeaway visually
    ax.fill_between([0, 1], [0, 0], [0, 1], color=T10["blue"], alpha=0.04,
                    zorder=0)

    # Scatter, alpha + thin white edge for separation
    for v, color in VARIANT_COLOR.items():
        sub = df[df.variant == v]
        ax.scatter(sub.ece_token_unnormalized, sub.ece_token_normalized,
                   s=34, alpha=0.72, color=color,
                   edgecolor="white", linewidth=0.6,
                   label=VARIANT_SHORT[v], zorder=3)

    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel(r"ECE_token  (unnormalized: raw $P(l^*)$)")
    ax.set_ylabel(r"ECE_token  (normalized: $P(l^*)/\sum_{l\in\mathcal{L}} P(l)$)")
    ax.set_title("Label-set normalisation reshapes ECE_token across the grid")
    add_subtitle(ax, "125 cells  ·  5 primary instruct models × 5 datasets × 5 variants")

    # Legend in the empty upper-left region
    ax.legend(loc="upper left", ncol=1, handletextpad=0.4, borderaxespad=0.6,
              labelspacing=0.45)

    # Plain takeaway hint in the empty lower-right
    ax.text(0.98, 0.005,
            "points below diagonal: normalisation reduces ECE_token",
            transform=ax.transAxes, fontsize=8.2, color=MUTED,
            ha="right", va="bottom", style="italic")
    ax.set_aspect("equal", adjustable="box")
    save_both(fig, "fig1_normalization_scatter_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 2 — MMLU-Pro paired bars
# ────────────────────────────────────────────────────────────────────────────

def fig2_mmlu_pro_paired_bars() -> None:
    df = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    D2_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
    df = df[(df.phrasing == "decimal_01") & (df.vpr >= 0.80) &
            (df.variant.isin(D2_VARIANTS))].copy()
    agg = (df.groupby("model")
             .agg(mean_conf_verbal=("mean_conf_verbal", "mean"),
                  accuracy=("accuracy_on_verbal", "mean"),
                  mean_conf_token=("mean_conf_token_paired", "mean"),
                  overconf_vs_acc=("overconf_vs_acc", "mean"),
                  overconf_vs_token=("overconf_vs_token", "mean"))
             .reindex(PRIMARY_INSTRUCT).reset_index())

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(agg))
    width = 0.26

    ax.bar(x - width, agg.mean_conf_verbal, width,
           label="mean verbal confidence", color=T10["red"],
           edgecolor="white", linewidth=0.6)
    ax.bar(x,         agg.accuracy, width,
           label="accuracy", color=INK,
           edgecolor="white", linewidth=0.6)
    ax.bar(x + width, agg.mean_conf_token, width,
           label=r"mean token $P(l^*)$", color=T10["blue"],
           edgecolor="white", linewidth=0.6)

    # Δ-from-accuracy above red bar; Δ-from-token above blue bar.
    for i, r in agg.iterrows():
        ax.text(i - width, r.mean_conf_verbal + 0.022,
                fr"Δ$_{{acc}}$ {r.overconf_vs_acc:+.2f}",
                ha="center", va="bottom", fontsize=8.2, color=T10["red"],
                fontweight="semibold")
        ax.text(i + width, r.mean_conf_token + 0.022,
                fr"Δ$_{{tok}}$ {r.overconf_vs_token:+.2f}",
                ha="center", va="bottom", fontsize=8.2, color=T10["blue"],
                fontweight="semibold")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in agg.model])
    ax.set_ylabel("mean value on MMLU-Pro")
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("Verbal confidence consistently overshoots both accuracy and token $P(l^*)$")
    add_subtitle(ax, "MMLU-Pro · decimal_01 phrasing · D2 variants passing VPR≥0.80 · primary instruct models")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
              handletextpad=0.5, columnspacing=1.5)
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", alpha=0.25)
    save_both(fig, "fig2_mmlu_pro_paired_bars_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure A2 — reliability diagrams (appendix)
# ────────────────────────────────────────────────────────────────────────────

def figA2_reliability_diagrams() -> None:
    sig = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    D2_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]
    valid = sig[(sig.phrasing == "decimal_01") & (sig.vpr >= 0.80) &
                (sig.variant.isin(D2_VARIANTS))][["model", "variant"]]
    bins = pd.read_csv(TABLES / "mmlu_pro_reliability_bins.csv")
    bins = bins[bins.phrasing == "decimal_01"].merge(valid, on=["model", "variant"])

    # 2×3 grid so the figure fits a single-column width; 6th slot hosts
    # the shared legend and pooling note.
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    # 10 fixed-width bins (0.0–0.1, …, 0.9–1.0); plot continuously across all
    # of them so empty bins appear at accuracy 0 instead of producing gaps.
    all_bins = np.arange(10)
    bin_centers = all_bins * 0.1 + 0.05

    for ax, model in zip(axes_flat[:5], PRIMARY_INSTRUCT):
        sub = bins[bins.model == model]
        for kind, color in (("verbal", T10["red"]), ("token", T10["blue"])):
            s = sub[sub.conf_kind == kind].dropna(subset=["mean_conf", "mean_acc"])
            if s.empty:
                continue
            s = s[s.n >= 5]
            agg = (s.groupby("bin_idx")
                     .apply(lambda g: pd.Series({
                        "mean_conf": np.average(g.mean_conf, weights=g.n),
                        "mean_acc": np.average(g.mean_acc, weights=g.n),
                        "n": g.n.sum(),
                     }))
                     .reset_index())

            present = dict(zip(agg.bin_idx.astype(int),
                               zip(agg.mean_conf, agg.mean_acc)))
            xs, ys, filled = [], [], []
            for b in all_bins:
                if b in present:
                    mc, ma = present[b]
                    xs.append(mc); ys.append(ma); filled.append(True)
                else:
                    xs.append(bin_centers[b]); ys.append(0.0); filled.append(False)

            xs_arr = np.asarray(xs); ys_arr = np.asarray(ys)
            filled_arr = np.asarray(filled)
            ax.plot(xs_arr, ys_arr, color=color, lw=1.6, label=kind, zorder=2)
            # solid markers for real bins, hollow for zero-fill bins
            ax.plot(xs_arr[filled_arr], ys_arr[filled_arr],
                    linestyle="none", marker="o", ms=4.5, color=color,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            ax.plot(xs_arr[~filled_arr], ys_arr[~filled_arr],
                    linestyle="none", marker="o", ms=3.5,
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.0, zorder=3)
        ax.plot([0, 1], [0, 1], ls="--", color="#3a3a3a", lw=0.9, zorder=0)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(DISPLAY[model], fontsize=10, fontweight="bold",
                     loc="left", pad=6)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_aspect("equal", adjustable="box")

    # Gemma sits above the off-axis legend slot, so sharex hid its ticks —
    # force them back on and give it an x-label too.
    axes[0, 2].tick_params(axis="x", which="both", labelbottom=True)
    axes[0, 2].set_xlabel("mean confidence")
    for ax in axes[-1, :2]:
        ax.set_xlabel("mean confidence")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy in bin")

    # 6th slot: clean legend + context note, no axes
    leg_ax = axes_flat[5]
    leg_ax.axis("off")
    handles = [plt.Line2D([0], [0], color=T10["red"], lw=2.0, marker="o",
                           ms=5, mec="white", label="verbal confidence"),
               plt.Line2D([0], [0], color=T10["blue"], lw=2.0, marker="o",
                           ms=5, mec="white", label=r"token $P(l^*)$"),
               plt.Line2D([0], [0], color="#3a3a3a", lw=0.9, ls="--",
                           label="perfect calibration")]
    leg_ax.legend(handles=handles, loc="upper left",
                  bbox_to_anchor=(0.0, 0.98), frameon=False, fontsize=9,
                  handletextpad=0.6, labelspacing=0.7)
    leg_ax.text(0.0, 0.30,
                "MMLU-Pro · decimal_01\nD2 variants pooled\n(bins with n ≥ 5)",
                transform=leg_ax.transAxes, fontsize=8.4, color=MUTED,
                ha="left", va="top", linespacing=1.35)

    fig.suptitle("Verbal curves sit below diagonal; token curves track it more tightly",
                 fontsize=11, fontweight="bold", x=0.02, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_both(fig, "figA2_reliability_diagrams_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 3 — VPR heatmap, two panels
# ────────────────────────────────────────────────────────────────────────────

def fig3_vpr_heatmap() -> None:
    df = pd.read_csv(TABLES / "per_variant_vpr.csv")
    df = df[df.model.isin(PRIMARY_INSTRUCT)].copy()

    variants = [
        "surface_paraphrase",
        "instruction_reorder",
        "fewshot_3",
        "implicit_framing",
        "format_change",
    ]
    variant_labels = [VARIANT_SHORT[v] for v in variants]

    min_vpr = (
        df.pivot_table(index="model", columns="variant", values="vpr", aggfunc="min")
        .reindex(index=PRIMARY_INSTRUCT, columns=variants)
    )

    mistral = (
        df[df.model == "mistral-7b-instruct"]
        .pivot_table(index="dataset", columns="variant", values="vpr", aggfunc="first")
        .reindex(columns=variants)
    )
    dataset_order = ["sst2", "mnli", "ag_news", "arc_challenge", "mmlu_pro_reasoning"]
    mistral = mistral.reindex(index=dataset_order)

    cmap = LinearSegmentedColormap.from_list(
        "vpr_warm",
        [
            (0.00, "#8E1B1B"),
            (0.40, "#E17E54"),
            (0.79, "#F3E8D8"),
            (1.00, "#EBEFE7"),
        ],
    )

    fig, (axA, axB) = plt.subplots(
        1, 2,
        figsize=(10.6, 4.1),
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.22},
    )
    # Attach cbar directly to axB with fixed-inch padding, so the A↔B gap
    # and the B↔cbar gap are controlled independently.
    divider = make_axes_locatable(axB)
    cax = divider.append_axes("right", size="3.5%", pad=0.12)

    def draw_panel(ax, mat, y_labels, title_main, title_sub, highlight_mask=None):
        im = ax.imshow(mat.values, vmin=0, vmax=1, cmap=cmap, aspect="auto")

        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels(variant_labels, rotation=0, fontsize=8.5)
        ax.set_yticks(range(mat.shape[0]))
        ax.set_yticklabels(y_labels, fontsize=8.5)

        ax.set_title(
            title_main,
            fontsize=10.5,
            fontweight="bold",
            loc="left",
            pad=24,
        )
        ax.text(
            0.0,
            1.035,
            title_sub,
            transform=ax.transAxes,
            fontsize=8.6,
            color=MUTED,
            ha="left",
            va="bottom",
        )

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if pd.isna(v):
                    continue
                textcolor = "white" if v < 0.30 else INK
                weight = "bold" if v < 0.80 else "regular"
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color=textcolor,
                    fontweight=weight,
                )

        if highlight_mask is None:
            highlight_mask = (~pd.isna(mat.values)) & (mat.values < 0.80)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if highlight_mask[i, j]:
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5),
                            1,
                            1,
                            fill=False,
                            edgecolor="#111",
                            lw=1.4,
                            zorder=5,
                        )
                    )

        ax.grid(which="major", visible=False)
        ax.grid(which="minor", visible=False)
        ax.tick_params(which="minor", length=0)

        for sp in ax.spines.values():
            sp.set_visible(False)

        return im

    draw_panel(
        axA,
        min_vpr,
        [DISPLAY[m] for m in PRIMARY_INSTRUCT],
        "A. Minimum VPR across 5 datasets",
        "bold-outlined cells fall below the 0.80 parse threshold",
    )

    imB = draw_panel(
        axB,
        mistral,
        [DS_SHORT[d] for d in dataset_order],
        "B. Mistral-7B VPR by dataset × variant",
        "the surf column collapses on all five datasets",
    )

    cbar = fig.colorbar(imB, cax=cax)
    cbar.set_label("Verbal Parse Rate (VPR)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)

    # Remove the default 0.8 tick so it does not clash with the custom threshold label
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 1.0])

    # Draw threshold line
    cbar.ax.axhline(0.80, color="#111", lw=1.2, ls="--")

    # Custom threshold label
    cbar.ax.text(
        1.18,
        0.80,
        "0.80",
        transform=cbar.ax.get_yaxis_transform(),
        fontsize=7.5,
        va="center",
        ha="left",
        color="#111",
    )

    fig.subplots_adjust(top=0.92)

    save_both(fig, "fig3_vpr_heatmap_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 4 — format_change catastrophe
# ────────────────────────────────────────────────────────────────────────────

def fig4_format_change_catastrophe() -> None:
    df = pd.read_csv(TABLES / "format_change_drops.csv")
    df = df[df.is_primary].copy()
    df["display"] = df.model.map(DISPLAY)
    df = df.set_index("model").loc[PRIMARY_INSTRUCT].reset_index()

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(df))
    width = 0.36

    ax.bar(x - width / 2, df.arc_c_mean_other4_acc, width,
           label="mean of 4 other variants", color=T10["blue"],
           edgecolor="white", linewidth=0.6)
    ax.bar(x + width / 2, df.arc_c_format_change_acc, width,
           label="format_change", color=T10["red"],
           edgecolor="white", linewidth=0.6)

    # Dominant dashed baseline
    ax.axhline(0.25, color=INK, ls=(0, (6, 4)), lw=1.4, alpha=0.9, zorder=1)
    ax.text(len(df) - 0.4, 0.255, "4-choice random baseline (0.25)",
            fontsize=8.2, ha="right", va="bottom", color=INK, style="italic")

    # Drop labels above each red bar — arrows removed per review feedback
    for i, r in df.iterrows():
        ax.text(i + width / 2, r.arc_c_format_change_acc + 0.015,
                f"{r.drop_pct:.0f}%",
                ha="center", va="bottom", fontsize=9.5, color=T10["red"],
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in df.model])
    ax.set_ylabel("ARC-Challenge accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("A single prompt-format swap collapses ARC-C accuracy toward random")
    add_subtitle(ax, "primary instruct models (5 families) · first-character scorer")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              handletextpad=0.5, columnspacing=1.5)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    save_both(fig, "fig4_format_change_catastrophe_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Figure 5 — Robustness vs size
# ────────────────────────────────────────────────────────────────────────────

def fig5_robustness_vs_size() -> None:
    spread = pd.read_csv(TABLES / "h3_spread_family.csv")
    ci = pd.read_csv(TABLES / "bootstrap_ci.csv")
    ci_sst = ci[ci.dataset == "sst2"].set_index("model")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    # Regression line on log(size) vs spread (weak but visually informative)
    xs = np.log10(spread.size_b.values)
    ys = spread.sst2.values
    slope, intercept = np.polyfit(xs, ys, 1)
    x_line = np.linspace(spread.size_b.min() * 0.85,
                         spread.size_b.max() * 1.15, 100)
    y_line = slope * np.log10(x_line) + intercept
    ax.plot(x_line, y_line, color=T10["gray"], lw=1.6, ls="--",
            zorder=1, label="OLS on log(size)")

    # Scatter
    for _, r in spread.iterrows():
        color = FAMILY_COLOR.get(r.family, "#777")
        ax.scatter([r.size_b], [r.sst2], s=110, color=color,
                   edgecolor="white", linewidth=1.0, zorder=3)

    # Error bars for the two with precomputed CIs
    for m, size in [("phi-4-mini-instruct", 3.8), ("mistral-7b-instruct", 7.2)]:
        if m in ci_sst.index:
            row = ci_sst.loc[m]
            lo, hi, sp = row.ci_lo, row.ci_hi, row.spread_obs
            ax.errorbar([size], [sp], yerr=[[sp - lo], [hi - sp]],
                        fmt="none", color=INK, capsize=3, lw=1.0, zorder=2)

    # Hand-tuned label offsets (points_offset in display points)
    LABEL_OFFSET = {
        "llama-3.2-1b-instruct":       (8, -4),
        "gemma-3-1b-instruct":         (8, 6),
        "smollm2-1.7b-instruct":       (10, 0),
        "qwen-2.5-3b-instruct":        (-10, 0),
        "llama-3.2-3b-instruct":       (8, 4),
        "phi-4-mini-instruct":         (10, 2),
        "gemma-3-4b-instruct":         (8, 4),
        "mistral-7b-instruct":         (-8, 10),
        "qwen-2.5-7b-instruct":        (-8, -12),
        "deepseek-r1-distill-qwen-7b": (-10, -4),
    }
    for _, r in spread.iterrows():
        dx, dy = LABEL_OFFSET.get(r.model, (6, 6))
        ha = "left" if dx >= 0 else "right"
        va = "bottom" if dy >= 0 else "top"
        ax.annotate(DISPLAY.get(r.model, r.model),
                    xy=(r.size_b, r.sst2),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.3, color=INK, ha=ha, va=va)

    # Log x-axis with clean ticks
    ax.set_xscale("log")
    ticks = [1, 1.5, 2, 3, 4, 7, 10]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.85, 11)
    ax.set_ylim(-0.05, 1.0)

    ax.set_xlabel("model size (B parameters, log scale)")
    ax.set_ylabel("SST-2 prompt-perturbation spread\n(max − min accuracy, 4 variants)")
    ax.set_title("No clear relationship between model size and prompt-perturbation spread")
    add_subtitle(ax, fr"Spearman $\rho$(size, spread) = +0.26,  p = 0.47  ·  10 instruct models")

    # Compact family legend along the bottom so it doesn't cover data
    fam_handles = [mpatches.Patch(color=FAMILY_COLOR[f], label=f)
                   for f in ["llama", "phi", "gemma", "mistral", "qwen",
                             "smollm", "deepseek"]
                   if f in spread.family.unique()]
    ax.legend(handles=fam_handles,
              loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=7, frameon=False,
              handletextpad=0.35, columnspacing=1.1)
    save_both(fig, "fig5_robustness_vs_size_v2")
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    set_modern_style()
    print(f"Writing v2 figures to: {FIGURES}\n")
    for name, fn in [
        ("Figure 1 — Normalization scatter",           fig1_normalization_scatter),
        ("Figure 2 — MMLU-Pro signed overconfidence",  fig2_mmlu_pro_paired_bars),
        ("Figure A2 — reliability diagrams",           figA2_reliability_diagrams),
        ("Figure 3 — VPR heatmap",                     fig3_vpr_heatmap),
        ("Figure 4 — format_change catastrophe",       fig4_format_change_catastrophe),
        ("Figure 5 — Robustness vs size",              fig5_robustness_vs_size),
    ]:
        print(name)
        fn()
        print()
    print("All v2 figures written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
