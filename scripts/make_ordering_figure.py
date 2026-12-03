"""
Instruction-reordering effect: paired, example-level, with percentile bootstrap CIs
(n=1000, seed 42) matching the paper's procedure elsewhere.

Writes ordering_effect.csv alongside the figure so every plotted value is auditable.
"""
import json, glob, os, csv, zlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
_REPO = Path(__file__).resolve().parent.parent
ROOT = os.environ.get("SLM_RESULTS", str(_REPO / "results" / "full"))
OUT = Path(os.environ.get("FIG_OUT", _REPO / "results" / "figures"))
OUT.mkdir(exist_ok=True, parents=True)
CM = 1/2.54
W = float(os.environ.get("FIG_W", 16.9)) * CM
H = float(os.environ.get("FIG_H", 11.3)) * CM

PRIMARY = ["llama-3.2-3b-instruct","phi-4-mini-instruct","gemma-3-4b-instruct",
           "mistral-7b-instruct","qwen-2.5-7b-instruct"]
DISPLAY = {"llama-3.2-3b-instruct":"Llama-3.2-3B","phi-4-mini-instruct":"Phi-4-mini",
           "gemma-3-4b-instruct":"Gemma-3-4B","mistral-7b-instruct":"Mistral-7B",
           "qwen-2.5-7b-instruct":"Qwen-2.5-7B"}
_ALL = [("ag_news","AG News"),("sst2","SST-2"),("mnli","MNLI"),
        ("arc_challenge","ARC-C"),("mmlu_pro_reasoning","MMLU-Pro")]
# FIG_CLS_ONLY=1 renders just the two benchmarks where the effect lives (poster version)
DS = _ALL[:2] if os.environ.get("FIG_CLS_ONLY") else _ALL
CLS = {"ag_news","sst2"}   # single-sentence classification
OTHERS = ["surface_paraphrase","fewshot_3","implicit_framing"]

NAVY, TEAL, TERRA, GREY = "#172B3A", "#176B73", "#BD6347", "#9FA9AE"
RULE, FAINT = "#546066", "#D8DEE1"
NARROW = W < 20*CM
BIG = bool(os.environ.get("FIG_CLS_ONLY"))   # poster build: read from 1.5 m
plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
    "font.size":13 if BIG else 10.5,
    "axes.labelsize":14.5 if BIG else 10.5,
    "xtick.labelsize":13 if BIG else 10,
    "ytick.labelsize":13.5 if BIG else 9.5,
    "axes.edgecolor":RULE,"axes.linewidth":.8,"xtick.color":RULE,"ytick.color":RULE,
    "text.color":NAVY,"axes.labelcolor":NAVY,
    "figure.facecolor":"none","axes.facecolor":"none",
    "savefig.facecolor":"none","savefig.edgecolor":"none","pdf.fonttype":42})

def _rng(model, ds):
    # seeded per cell so results do not depend on iteration order
    return np.random.default_rng(42 + zlib.crc32(f"{model}/{ds}".encode()) % 1000000)

def cell(model, ds):
    hits = glob.glob(f"{ROOT}/{model}/*/{ds}/per_example.jsonl")
    if not hits: return None
    by = {}
    for line in open(hits[0]):
        r = json.loads(line)
        if r.get("variant") in OTHERS + ["instruction_reorder"]:
            by.setdefault(r["variant"], {})[r["id"]] = bool(r["correct"])
    if "instruction_reorder" not in by: return None
    ids = set(by["instruction_reorder"])
    for v in OTHERS: ids &= set(by.get(v, {}))
    ids = sorted(ids)
    if len(ids) < 100: return None
    R = np.array([by["instruction_reorder"][i] for i in ids], float)
    O = np.array([[by[v][i] for i in ids] for v in OTHERS], float).mean(axis=0)
    d = O - R
    rng = _rng(model, ds)
    boot = np.array([d[rng.integers(0, len(ids), len(ids))].mean() for _ in range(1000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, R.mean(), O.mean(), len(ids)

rows, ylab, ypos, cols = [], [], [], []
y = 0
for ds, dlab in DS:
    for m in PRIMARY:
        c = cell(m, ds)
        if not c: continue
        mean, lo, hi, r, o, n = c
        rows.append(dict(model=m, dataset=ds, reorder_acc=round(r,4),
                         others_acc=round(o,4), drop=round(mean,4),
                         ci_lo=round(lo,4), ci_hi=round(hi,4), n=n))
        ylab.append(DISPLAY[m]); ypos.append(y)
        cols.append(TERRA if (ds in CLS and lo > 0) else GREY)
        y += 1
    y += 0.9   # gap between datasets

with open(OUT/("ordering_effect_cls.csv" if os.environ.get("FIG_CLS_ONLY") else "ordering_effect.csv"),"w",newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(figsize=(W,H))
fig.subplots_adjust(left=0.30 if NARROW else 0.20, right=0.845, top=0.97, bottom=0.145)
yy = np.array(ypos, float)
for i, r in enumerate(rows):
    ax.plot([r["ci_lo"], r["ci_hi"]], [yy[i]]*2, color=cols[i], lw=3.2 if BIG else 2.4,
            solid_capstyle="round", alpha=.85, zorder=3)
ax.scatter([r["drop"] for r in rows], yy, s=72 if BIG else 46, color=cols,
           edgecolor="white", linewidth=.9, zorder=4)
ax.axvline(0, color=RULE, lw=1.3, zorder=2)

# dataset band labels in a gutter of their own on the right
bandlab = []
seen, start = None, 0
for i, r in enumerate(rows):
    if r["dataset"] != seen:
        if seen is not None:
            lab = dict(DS)[seen]
            bandlab.append(ax.text(1.03, (yy[start]+yy[i-1])/2, lab,
                    transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=14.5 if BIG else 10.5, fontweight="bold",
                    color=TERRA if seen in ("ag_news","sst2") else GREY))
        seen, start = r["dataset"], i
lab = dict(DS)[seen]
bandlab.append(ax.text(1.03, (yy[start]+yy[-1])/2, lab,
        transform=ax.get_yaxis_transform(),
        ha="left", va="center", fontsize=14.5 if BIG else 10.5, fontweight="bold",
        color=TERRA if seen in ("ag_news","sst2") else GREY))

ax.set_yticks(yy); ax.set_yticklabels(ylab)
ax.invert_yaxis()
ax.set_xlabel("accuracy lost by reordering the instruction")
ax.set_xlim(0.0, 0.60) if os.environ.get("FIG_CLS_ONLY") else ax.set_xlim(-0.14, 0.60)
ax.grid(axis="x", color=FAINT, lw=.7, zorder=0); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
# fit the left gutter to the widest model name instead of reserving a fixed
# fraction: at 16.9 cm the old 0.30 left ~2.4 cm of dead space
_px = fig.get_figwidth() * fig.dpi
for _ in range(2):
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    _l = max(t.get_window_extent(renderer=_r).width for t in ax.get_yticklabels())
    _g = max(t.get_window_extent(renderer=_r).width for t in bandlab)
    fig.subplots_adjust(left=(_l + 10) / _px, right=1 - (_g + 14) / _px)

fig.savefig(OUT/("figure_order_cls.pdf" if os.environ.get("FIG_CLS_ONLY") else "figure_order.pdf"), transparent=True)
fig.savefig(OUT/("figure_order_cls.png" if os.environ.get("FIG_CLS_ONLY") else "figure_order.png"), dpi=300, transparent=True)
print(f"wrote to {OUT} ({len(rows)} cells)")
