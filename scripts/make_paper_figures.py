"""
Regenerate the TAE paper figures from the existing result tables.

Same source CSVs and same selection logic as
slm-benchmarking/scripts/build_observation_figures_v2.py. Nothing is
recomputed from raw generations and no new analysis is performed; only the
visual presentation changes.

Style goals: match the manuscript. The body font of arxiv.sty is Computer
Modern, so the figures use cmr10 at a size that renders at ~9pt when the PDF
is included at \\linewidth. In-figure titles are dropped because the LaTeX
caption carries them.

Run: python3 scripts/make_paper_figures.py
"""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

REPO = Path(__file__).resolve().parent.parent
TABLES = Path(os.environ.get("SLM_TABLES", REPO / "results" / "tables"))
OUT = Path(os.environ.get("FIG_OUT", REPO / "results" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = [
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
D2_VARIANTS = ["surface_paraphrase", "instruction_reorder", "implicit_framing"]

# Muted palette chosen to sit beside Computer Modern text and to stay
# separable in grayscale (distinct lightness, not just hue).
INK = "#1A1A1A"
BLUE = "#35618F"   # reference / baseline condition
RED = "#B23A48"    # failure condition
GREEN = "#3F7D58"  # repaired condition
SAGE = "#7FA891"   # repaired, secondary
GRAY = "#8C8C8C"
RULE = "#4D4D4D"

# neurips_2026.sty text block is 5.5in; generate at final size so LaTeX does no
# scaling and 9pt in the figure stays 9pt on the page.
WIDTH = 5.5

FAMILY_COLORS = {
    "llama": BLUE, "phi": GREEN, "gemma": RED,
    "qwen": "#8C6D3F", "mistral": "#6B5B95",
    "smollm": GRAY, "deepseek": "#2F6F6F",
}


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,      # cmr10 has no U+2212
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.edgecolor": "#4D4D4D",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def tidy(ax, grid_axis="y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="#D9D9D9", linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)


def save(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote figure/{stem}.pdf")


# --------------------------------------------------------------------------
def load_repair() -> pd.DataFrame:
    p1 = pd.read_csv(TABLES / "diagnostic4_repair.csv")
    p2 = pd.read_csv(TABLES / "diagnostic4_repair_path2.csv")
    df = p1[["model", "non_fc_mean", "original_acc", "repaired_acc",
             "recovery_frac_of_gap"]].rename(
        columns={"repaired_acc": "path1", "recovery_frac_of_gap": "rec1"})
    df = df.merge(
        p2[["model", "repaired_acc", "recovery_frac_of_gap"]].rename(
            columns={"repaired_acc": "path2", "recovery_frac_of_gap": "rec2"}),
        on="model")
    return df.set_index("model").reindex(PRIMARY).reset_index()


def fig_arc_collapse() -> None:
    """Faithful restyle: baseline vs first-character evaluator."""
    df = load_repair()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    x = np.arange(len(df))
    w = 0.34

    ax.bar(x - w / 2, df.non_fc_mean, w, color=BLUE, edgecolor="none",
           label="mean of four other variants")
    ax.bar(x + w / 2, df.original_acc, w, color=RED, edgecolor="none",
           label="chain-of-thought prompt, first-character evaluator")

    ax.axhline(0.25, color=RULE, linestyle=(0, (5, 3)), linewidth=0.9, zorder=3)

    for i, r in df.iterrows():
        drop = (r.original_acc - r.non_fc_mean) / r.non_fc_mean
        # knockout box so labels near 0.25 do not merge with the baseline rule
        ax.text(i + w / 2, r.original_acc + 0.022, f"{drop*100:.0f}%",
                ha="center", va="bottom", fontsize=8.5, color=RED, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.9))

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in df.model])
    ax.set_ylabel("ARC-Challenge accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.6, len(df) - 0.4)
    tidy(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=RULE, linestyle=(0, (5, 3)), linewidth=0.9))
    labels.append("random baseline (0.25)")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.16),
              ncol=3, frameon=False, handlelength=1.4, columnspacing=1.8,
              borderaxespad=0.0)
    save(fig, "fig_arc_collapse")


def fig_arc_repair() -> None:
    """Alternative main figure: collapse plus both evaluator repairs."""
    df = load_repair()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    x = np.arange(len(df))
    w = 0.2

    ax.bar(x - 1.5 * w, df.non_fc_mean, w, color=BLUE, edgecolor="none",
           label="reference: four other variants")
    ax.bar(x - 0.5 * w, df.original_acc, w, color=RED, edgecolor="none",
           label="first-character evaluator")
    ax.bar(x + 0.5 * w, df.path1, w, color=SAGE, edgecolor="none",
           label="Path 1: regex re-parse")
    ax.bar(x + 1.5 * w, df.path2, w, color=GREEN, edgecolor="none",
           label="Path 2: constrained extraction")

    ax.axhline(0.25, color=RULE, linestyle=(0, (5, 3)), linewidth=0.9, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in df.model])
    ax.set_ylabel("ARC-Challenge accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.6, len(df) - 0.4)
    tidy(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=RULE, linestyle=(0, (5, 3)), linewidth=0.9))
    labels.append("4-choice random baseline (0.25)")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.18),
              ncol=3, frameon=False, handlelength=1.2, columnspacing=1.6,
              borderaxespad=0.0)
    save(fig, "fig_arc_repair")


# --------------------------------------------------------------------------
def load_signed() -> pd.DataFrame:
    df = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    df = df[(df.phrasing == "decimal_01") & (df.vpr >= 0.80)
            & (df.variant.isin(D2_VARIANTS))]
    agg = (df.groupby("model")
             .agg(verbal=("mean_conf_verbal", "mean"),
                  acc=("accuracy_on_verbal", "mean"),
                  token=("mean_conf_token_paired", "mean"),
                  d_acc=("overconf_vs_acc", "mean"),
                  d_tok=("overconf_vs_token", "mean"),
                  n_var=("variant", "count"))
             .reindex(PRIMARY).reset_index())
    return agg


def fig_mmlu_confidence() -> None:
    agg = load_signed()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    x = np.arange(len(agg))
    w = 0.26

    ax.bar(x - w, agg.verbal, w, color=RED, edgecolor="none",
           label="mean verbal confidence")
    ax.bar(x, agg.acc, w, color=INK, edgecolor="none", label="accuracy")
    ax.bar(x + w, agg.token, w, color=BLUE, edgecolor="none",
           label=r"mean token $P(\ell^*)$")

    for i, r in agg.iterrows():
        ax.text(i - w, r.verbal + 0.02, rf"$\Delta_{{acc}}\,{r.d_acc:+.2f}$", ha="center",
                va="bottom", fontsize=8, color=RED)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in agg.model])
    ax.set_ylabel("mean value on MMLU-Pro")
    ax.set_ylim(0, 1.16)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.6, len(agg) - 0.4)
    tidy(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3,
              frameon=False, handlelength=1.1, columnspacing=1.8,
              borderaxespad=0.0)
    save(fig, "fig_mmlu_confidence")


# --------------------------------------------------------------------------
def fig_spread_vs_size() -> None:
    df = pd.read_csv(TABLES / "h3_full_spread_table.csv").sort_values("size_b")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.92, 3.0))

    for _, r in df.iterrows():
        ax.scatter(r.size_b, r.sst2, s=38,
                   color=FAMILY_COLORS.get(r.family, GRAY),
                   edgecolor="white", linewidth=0.7, zorder=3)

    # Label placement: the two 1.0B points share an x, and the 3.1/3.8B pair
    # sits close in log space, so those four get horizontal offsets instead.
    offsets = {
        "llama-3.2-1b-instruct": (9, -3, "left"),
        "gemma-3-1b-instruct": (9, -3, "left"),
        "smollm2-1.7b-instruct": (0, 9, "center"),
        "qwen-2.5-3b-instruct": (-9, -3, "right"),
        "llama-3.2-3b-instruct": (0, 9, "center"),
        "phi-4-mini-instruct": (9, -3, "left"),
        "gemma-3-4b-instruct": (0, 9, "center"),
        "deepseek-r1-distill-qwen-7b": (0, 9, "center"),
        "mistral-7b-instruct": (0, 9, "center"),
        "qwen-2.5-7b-instruct": (0, -13, "center"),
    }
    for _, r in df.iterrows():
        dx, dy, ha = offsets.get(r.model, (0, 9, "center"))
        ax.annotate(DISPLAY.get(r.model, r.model), (r.size_b, r.sst2),
                    textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va="center" if ha != "center" else "bottom",
                    fontsize=7.5, color="#3D3D3D")

    ax.set_xscale("log")
    ax.set_xlim(0.72, 11)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 7, 10]))
    ax.xaxis.set_major_formatter(lambda v, p: f"{v:g}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("parameter count (B, log scale)")
    ax.set_ylabel("SST-2 prompt-perturbation spread")
    ax.set_ylim(-0.06, 1.10)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    tidy(ax, grid_axis="both")
    ax.text(0.02, 0.97, r"Spearman $\rho = +0.26$  ($p = 0.47$)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color="#3D3D3D")
    save(fig, "fig_spread_vs_size")


# --------------------------------------------------------------------------
def fig_reliability() -> None:
    sig = pd.read_csv(TABLES / "mmlu_pro_signed_confidence.csv")
    valid = sig[(sig.phrasing == "decimal_01") & (sig.vpr >= 0.80)
                & (sig.variant.isin(D2_VARIANTS))][["model", "variant"]]
    bins = pd.read_csv(TABLES / "mmlu_pro_reliability_bins.csv")
    bins = bins[bins.phrasing == "decimal_01"].merge(valid, on=["model", "variant"])

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), sharex=True, sharey=True)
    flat = axes.flatten()

    for ax, model in zip(flat[:5], PRIMARY):
        sub = bins[bins.model == model]
        ax.plot([0, 1], [0, 1], color=GRAY, linestyle=(0, (4, 3)),
                linewidth=0.8, zorder=1)
        for kind, color, marker in (("verbal", RED, "o"), ("token", BLUE, "s")):
            s = sub[sub.conf_kind == kind].dropna(subset=["mean_conf", "mean_acc"])
            s = s[s.n >= 5]
            if s.empty:
                continue
            agg = (s.groupby("bin_idx")
                    .apply(lambda g: pd.Series({
                        "mean_conf": np.average(g.mean_conf, weights=g.n),
                        "mean_acc": np.average(g.mean_acc, weights=g.n)}))
                    .reset_index()
                    .sort_values("bin_idx"))
            ax.plot(agg.mean_conf, agg.mean_acc, marker=marker, markersize=3,
                    linewidth=1.3, color=color, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.5)
        ax.set_title(DISPLAY[model], fontsize=8.5, pad=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal", adjustable="box")
        tidy(ax, grid_axis="both")

    flat[2].tick_params(labelbottom=True)
    legend_ax = flat[5]
    legend_ax.axis("off")
    handles = [
        Line2D([], [], color=RED, marker="o", markersize=3.5, linewidth=1.3,
               label="verbal confidence"),
        Line2D([], [], color=BLUE, marker="s", markersize=3.5, linewidth=1.3,
               label=r"token $P(\ell^*)$"),
        Line2D([], [], color=GRAY, linestyle=(0, (4, 3)), linewidth=0.8,
               label="perfect calibration"),
    ]
    legend_ax.legend(handles=handles, loc="center", frameon=False,
                     handlelength=1.6, labelspacing=0.8, fontsize=8.5)

    fig.supxlabel("mean predicted confidence", fontsize=9, y=0.04)
    fig.supylabel("empirical accuracy", fontsize=9, x=0.045)
    fig.subplots_adjust(wspace=0.18, hspace=0.32)
    save(fig, "fig_reliability")


# --------------------------------------------------------------------------
def verify() -> None:
    """Check regenerated aggregates against the values printed in the paper."""
    print("\nfidelity check against manuscript tables")
    ok = True

    rep = load_repair()
    published = {  # model -> (non_fc, first_char, path1, path2)
        "llama-3.2-3b-instruct": (0.751, 0.098, 0.712, 0.732),
        "phi-4-mini-instruct":   (0.842, 0.180, 0.848, 0.862),
        "gemma-3-4b-instruct":   (0.705, 0.198, 0.758, 0.786),
        "mistral-7b-instruct":   (0.783, 0.128, 0.748, 0.766),
        "qwen-2.5-7b-instruct":  (0.897, 0.104, 0.710, 0.896),
    }
    for _, r in rep.iterrows():
        exp = published[r.model]
        got = (r.non_fc_mean, r.original_acc, r.path1, r.path2)
        match = all(abs(a - b) < 5e-4 for a, b in zip(exp, got))
        ok &= match
        print(f"  {'ok ' if match else 'BAD'} Table 2 {DISPLAY[r.model]:14s} {got}")

    sig = load_signed()
    pub = {  # model -> (verbal, acc, token, n_var)
        "llama-3.2-3b-instruct": (0.828, 0.228, 0.224, 3),
        "phi-4-mini-instruct":   (0.905, 0.297, 0.440, 2),
        "gemma-3-4b-instruct":   (0.941, 0.158, 0.690, 3),
        "mistral-7b-instruct":   (0.983, 0.276, 0.493, 2),
        "qwen-2.5-7b-instruct":  (0.931, 0.259, 0.595, 3),
    }
    for _, r in sig.iterrows():
        v, a, t, n = pub[r.model]
        match = (abs(r.verbal - v) < 6e-4 and abs(r.acc - a) < 6e-4
                 and abs(r.token - t) < 6e-4 and r.n_var == n)
        ok &= match
        print(f"  {'ok ' if match else 'BAD'} App. E  {DISPLAY[r.model]:14s} "
              f"verbal={r.verbal:.3f} acc={r.acc:.3f} token={r.token:.3f} n={r.n_var}")

    print("\nALL VALUES MATCH THE MANUSCRIPT" if ok else "\n!! MISMATCH -- do not ship")


if __name__ == "__main__":
    set_style()
    print("generating figures")
    fig_arc_collapse()
    fig_arc_repair()
    fig_mmlu_confidence()
    fig_spread_vs_size()
    fig_reliability()
    verify()
