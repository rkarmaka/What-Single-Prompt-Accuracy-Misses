"""
Re-derive every primary-grid number from stored generations under an explicitly
documented prediction definition.

Why this exists
---------------
Accuracy in the released results was produced by metrics.is_correct_mc
(`pred.startswith(gold) or last_line.startswith(gold)`), while conf_token was
produced by calibration.extract_pred_letter. Those are two different
definitions of "the model's prediction", so every ECE number paired
confidence-in-letter-X with correctness-of-starts-with-gold. The appendix also
documents extract_pred_letter as the accuracy scorer, which it is not.

This script fixes both problems: one canonical extractor drives accuracy and
confidence, and the whole scorer family is emitted so the canonical choice is
explicit and reversible.

No new inference. `prediction` holds full generated text and
`label_token_probs` holds the first-token letter distribution for every cell.

Run: python3 scripts/rederive_all.py
Out: results/tables/rederived_scorers.csv      (accuracy per scorer per cell)
     results/tables/rederived_calibration.csv  (consistent acc + ECE per cell)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.calibration import compute_ece_token  # noqa: E402
from src.evaluation.metrics import is_correct_mc  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FULL = REPO / "results" / "full"
TABLES = REPO / "results" / "tables"

PRIMARY = sorted(d.name for d in (REPO / "results" / "full").iterdir() if d.is_dir())
DATASETS = {"sst2": ("classification", "AB"),
            "mnli": ("classification", "ABC"),
            "ag_news": ("classification", "ABCD"),
            "arc_challenge": ("reasoning", "ABCD"),
            "mmlu_pro_reasoning": ("reasoning", "ABCDEFGHIJ")}
VARIANTS = ["surface_paraphrase", "instruction_reorder", "fewshot_3",
            "format_change", "implicit_framing"]


# ── scorer family ─────────────────────────────────────────────────────────
def s_extract_pred_letter(t: str, L: str) -> str | None:
    """CANONICAL. calibration.extract_pred_letter — first char of first line,
    else reverse-scan lines for a standalone letter."""
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if not lines:
        return None
    f = lines[0][0].upper()
    if f in L:
        return f
    for ln in reversed(lines):
        m = re.search(r"\b([A-Za-z])\b", ln)
        if m and m.group(1).upper() in L:
            return m.group(1).upper()
    return f if f in L else None


def s_naive_first_char(t: str, L: str) -> str | None:
    t = t.strip()
    return t[0].upper() if t and t[0].upper() in L else None


def s_last_line_first_char(t: str, L: str) -> str | None:
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if not lines:
        return None
    c = lines[-1][0].upper()
    return c if c in L else None


def _markers(L: str) -> list[re.Pattern]:
    cls = f"[{L}]"
    return [re.compile(p, re.IGNORECASE) for p in [
        rf"final\s+answer\s*(?:is)?\s*[:\-]?\s*\**\s*({cls})\b",
        rf"the\s+(?:correct\s+)?answer\s+is\s*[:\-]?\s*\**\s*({cls})\b",
        rf"\banswer\s*[:\-]\s*\**\s*({cls})\b",
        rf"letter\s+of\s+the\s+(?:correct\s+)?answer\s+is[:\s]*\**\s*({cls})\b",
    ]]


def s_marker_with_fallback(t: str, L: str) -> str | None:
    """Path-1 style: explicit marker (last wins) -> last standalone letter in
    the final 150 chars -> first char. Generalised beyond [A-D]."""
    if not t:
        return None
    text = t.strip()
    hits = [(m.end(), m.group(1).upper()) for p in _markers(L) for m in p.finditer(text)]
    if hits:
        hits.sort()
        return hits[-1][1]
    tail = re.findall(rf"\b([{L}])\b", text[-150:])
    if tail:
        return tail[-1].upper()
    return text[0].upper() if text[0].upper() in L else None


def s_last_standalone(t: str, L: str) -> str | None:
    h = re.findall(rf"\b([{L}])\b", t or "")
    return h[-1].upper() if h else None


def s_first_standalone(t: str, L: str) -> str | None:
    m = re.search(rf"\b([{L}])\b", t or "")
    return m.group(1).upper() if m else None


def s_boxed(t: str, L: str) -> str | None:
    h = re.findall(rf"\\boxed\s*\{{\s*\**\s*([{L}])\s*\**\s*\}}", t or "", re.IGNORECASE)
    return h[-1].upper() if h else None


def s_answer_tag(t: str, L: str) -> str | None:
    h = re.findall(rf"<answer>\s*\**\s*([{L}])\s*\**\s*</answer>", t or "", re.IGNORECASE)
    return h[-1].upper() if h else None


SCORERS = {
    "extract_pred_letter": s_extract_pred_letter,   # canonical
    "naive_first_char": s_naive_first_char,
    "last_line_first_char": s_last_line_first_char,
    "marker_with_fallback": s_marker_with_fallback,
    "last_standalone": s_last_standalone,
    "first_standalone": s_first_standalone,
    "boxed": s_boxed,
    "answer_tag": s_answer_tag,
}
CANONICAL = "extract_pred_letter"
# Rules that always return a label where one is recoverable. The marker-only
# rules (boxed, answer_tag) and naive_first_char are deliberately excluded
# from dispersion statistics: they abstain rather than mis-extract, and
# scoring an abstention as wrong conflates coverage with accuracy.
COMPLETE = ["extract_pred_letter", "last_line_first_char", "marker_with_fallback",
            "last_standalone", "first_standalone"]


# ── confidence ────────────────────────────────────────────────────────────
def conf_token(probs: dict[str, float], letter: str | None, L: str,
               normalize: bool) -> float | None:
    """Recompute first-token confidence for `letter` from the stored window.

    numerator variants: the shipped code breaks on the first case-variant it
    meets in a probability-descending dict, i.e. max-over-case. The
    denominator sums over both cases. We keep that asymmetry here so the
    output is comparable to the published numbers, and flag it in the report.
    """
    if not probs or letter is None:
        return None
    num = max((p for tok, p in probs.items() if tok.strip().upper() == letter), default=None)
    if num is None:
        return None
    if not normalize:
        return num
    denom = sum(p for tok, p in probs.items() if tok.strip().upper() in set(L))
    return num / denom if denom > 0 else None


def main() -> None:
    scorer_rows, calib_rows = [], []
    for model in PRIMARY:
        for ds, (task, L) in DATASETS.items():
            path = FULL / model / task / ds / "per_example.jsonl"
            if not path.exists():
                continue          # model still running, or cell not applicable
            recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            # Ten of the fifteen original models never stored label_token_probs.
            # recover_label_logprobs.py replayed the max_new_tokens=1 window for
            # them; splice it in here, keyed by (id, variant), so ECE_token can
            # cover every model instead of only the primary five. Stored windows
            # win where both exist, so the published primary numbers are
            # untouched and the recovered copy stays available for the
            # bf16-vs-fp16 comparison.
            rec_path = (REPO / "results" / "logprob_recovery" / model / ds
                        / "label_probs.jsonl")
            if rec_path.exists():
                extra = {}
                for line in rec_path.read_text().splitlines():
                    if line.strip():
                        e = json.loads(line)
                        extra[(e["id"], e["variant"])] = e.get("label_token_probs") or {}
                n_filled = 0
                for r in recs:
                    if not r.get("label_token_probs"):
                        got = extra.get((r["id"], r["variant"]))
                        if got:
                            r["label_token_probs"] = got
                            n_filled += 1
                if n_filled:
                    print(f"    {model}/{ds}: filled {n_filled} windows from recovery")
            for variant in VARIANTS:
                sub = [r for r in recs if r["variant"] == variant]
                if not sub:
                    continue
                gold = [str(r["label"]).strip().upper() for r in sub]
                texts = [str(r.get("prediction") or "") for r in sub]

                # -- accuracy under every scorer, plus the legacy shipped one
                for name, fn in SCORERS.items():
                    preds = [fn(t, L) for t in texts]
                    n_ext = sum(1 for p in preds if p is not None)
                    n_cor = sum(1 for p, g in zip(preds, gold) if p == g)
                    scorer_rows.append({
                        "model": model, "dataset": ds, "variant": variant,
                        "scorer": name, "n": len(sub),
                        "accuracy": round(n_cor / len(sub), 4),
                        "extraction_rate": round(n_ext / len(sub), 4),
                        "is_canonical": name == CANONICAL,
                        "is_complete": name in COMPLETE,
                    })
                legacy = [is_correct_mc(t, g) for t, g in zip(texts, gold)]
                scorer_rows.append({
                    "model": model, "dataset": ds, "variant": variant,
                    "scorer": "is_correct_mc_LEGACY", "n": len(sub),
                    "accuracy": round(sum(legacy) / len(sub), 4),
                    "extraction_rate": 1.0, "is_canonical": False, "is_complete": False,
                })

                # -- calibration, consistent: one extractor drives both
                preds = [s_extract_pred_letter(t, L) for t in texts]
                correct = [p == g for p, g in zip(preds, gold)]
                raw = [conf_token(r.get("label_token_probs") or {}, p, L, False)
                       for r, p in zip(sub, preds)]
                nrm = [conf_token(r.get("label_token_probs") or {}, p, L, True)
                       for r, p in zip(sub, preds)]
                verb = [r.get("conf_verbal") for r in sub]
                vpr = sum(1 for v in verb if v is not None) / len(sub)
                vmask = [(v, c) for v, c in zip(verb, correct) if v is not None]
                calib_rows.append({
                    "model": model, "dataset": ds, "variant": variant, "n": len(sub),
                    "family": model.split("-")[0],
                    "tuning": "base" if model.endswith("-base") else "instruct",
                    "accuracy_canonical": round(sum(correct) / len(sub), 4),
                    "accuracy_legacy": round(sum(legacy) / len(sub), 4),
                    "ece_token_raw": round(compute_ece_token(raw, correct)["ece"], 4),
                    "ece_token_norm": round(compute_ece_token(nrm, correct)["ece"], 4),
                    "ece_verbal": round(compute_ece_token([v for v, _ in vmask],
                                                          [c for _, c in vmask])["ece"], 4)
                                  if vmask else "",
                    "vpr": round(vpr, 4),
                    "conf_token_defined_rate": round(
                        sum(1 for x in nrm if x is not None) / len(sub), 4),
                })

    TABLES.mkdir(parents=True, exist_ok=True)
    for rows, name in [(scorer_rows, "rederived_scorers_allmodels.csv"),
                       (calib_rows, "rederived_calibration_allmodels.csv")]:
        with (TABLES / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote results/tables/{name}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
