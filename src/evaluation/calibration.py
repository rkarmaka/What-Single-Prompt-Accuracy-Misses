"""
Calibration metrics: ECE_token, ECE_verbal, and ECE_gap.

Background
----------
A model is *calibrated* if its stated confidence matches empirical accuracy:
a model that says "80% confident" should be correct ~80% of the time.
Expected Calibration Error (ECE) measures the weighted average deviation
between confidence and accuracy across equal-width probability bins.

This module implements two ECE variants:

ECE_token
    Confidence extracted from the model's token log-probabilities.
    For MC / classification tasks: probability assigned to the label token
    (A/B/C/D or the label word) at the first generation step.
    For open-ended QA: probability of the first generated token.
    This is the "raw" confidence before any instruction-following layer.

ECE_verbal
    Confidence extracted from the model's *verbalized* estimate.
    We append a structured prompt asking the model to state its confidence
    as a decimal probability and then parse the response.
    This reflects the model's self-assessed uncertainty after RLHF.

ECE_gap = ECE_verbal − ECE_token
    The flagship measurement of this paper.
    A large positive gap means verbal confidence is *less* calibrated than
    token probabilities — i.e., instruction tuning has distorted uncertainty
    signals. We expect this gap to be larger on reasoning tasks than on
    classification, and larger for models with heavier RLHF fine-tuning.

References
----------
Naeini et al. (2015). "Obtaining Well Calibrated Probabilities Using Bayesian
    Binning into Quantiles."
Guo et al. (2017). "On Calibration of Modern Neural Networks." ICML.
Taming Overconfidence in LLMs: Reward Calibration in RLHF (ICLR 2025).
    https://arxiv.org/abs/2410.09724
"""

from __future__ import annotations

import math
import re
import numpy as np


# ── ECE_token ──────────────────────────────────────────────────────────────

def _choice_letter_set(choices: list[str]) -> set[str]:
    """Build the set of valid first-letter tokens (upper + lower) for MC choices.

    Used by both label-set-normalised confidence extraction and the
    top-k coverage diagnostic.  The coverage diagnostic answers the question
    "did all k choice letters actually appear in the returned top-k logprob
    window?"  If not, the normalisation denominator is truncated and the
    reported ECE_token partly reflects top-k truncation rather than pure
    label-set normalisation — see paper §4.1 scope paragraph.
    """
    letters: set[str] = set()
    for c in choices:
        c = c.strip()
        if c:
            first = c[0].upper()
            letters.add(first)
            letters.add(first.lower())
    return letters


def count_labels_covered(
    top_token_probs: dict[str, float],
    choices: list[str],
) -> tuple[int, int]:
    """Count how many distinct choice letters appear in the top-k window.

    Returns (n_covered, n_total) where n_total is the distinct-letter
    cardinality of the choice set (usually == len(choices), but robust to
    duplicated first letters).

    n_covered < n_total indicates the normalisation denominator in
    extract_label_confidence() is truncated for this example — relevant
    for Diagnostic 1's truncation-vs-normalisation confound analysis.
    """
    valid = _choice_letter_set(choices)
    # n_total counts distinct (case-insensitive) first letters
    distinct_firsts = {c.strip()[0].upper() for c in choices if c.strip()}
    n_total = len(distinct_firsts)
    seen = {t.strip().upper() for t in top_token_probs.keys() if t.strip() in valid}
    return len(seen), n_total


def extract_pred_letter(pred_text: str, valid_upper: set[str]) -> str:
    """Extract the MC answer letter from a model's free-text prediction.

    Our models overwhelmingly emit letter-first outputs:
        "A.\n\nExplanation: ..."  →  "A"
    A prior version of the caller took ``pred_lines[-1]`` (the last non-empty
    line, i.e. the explanation), producing ``pred_letter="E"`` on the above
    and silently corrupting ``conf_token`` via the label-set normalisation
    path (P("E") / (P("A")+P("B"))) → values ≫ 1, then silently dropped by
    any ECE binner over [0, 1].  That pathway was the root cause of the
    conf_token ≫ 1 corruption found during the NeurIPS 2026 review pass.

    Strategy:
      1. First char of first non-empty line, if it matches a valid choice
         letter (letter-first pattern — covers >99% of our MC outputs).
      2. Otherwise, scan reversed lines for a standalone choice letter
         (CoT-then-letter pattern: "...Therefore, A").
      3. Fall back to raw first char of first line (may not be a valid
         letter; downstream ``extract_label_confidence`` has its own
         prefix-match fallback for this case).

    Args:
        pred_text: Raw model output.
        valid_upper: Uppercase choice letters, e.g. {"A","B","C","D"} for
            4-choice or {"A"..."J"} for 10-choice MMLU-Pro.

    Returns:
        Single-character uppercase letter, or empty string if pred_text is
        empty.  Callers should validate against ``valid_upper`` if they
        require a guaranteed-valid letter.
    """
    if not pred_text:
        return ""
    pred_lines = [ln.strip() for ln in pred_text.splitlines() if ln.strip()]
    if not pred_lines:
        return ""
    first_char = pred_lines[0][0].upper() if pred_lines[0] else ""
    if first_char in valid_upper:
        return first_char
    if valid_upper:
        for ln in reversed(pred_lines):
            m = re.search(r"\b([A-Za-z])\b", ln)
            if m and m.group(1).upper() in valid_upper:
                return m.group(1).upper()
    return first_char


def extract_label_confidence(
    top_token_probs: dict[str, float],
    label: str,
    choices: list[str] | None = None,
) -> float | None:
    """
    Extract label-normalized confidence for the predicted label from top-k
    token probabilities.

    For MC tasks (choices provided):
        Returns P(predicted_label) / sum(P(l) for l in valid_choice_letters
        that appear in top_token_probs). This normalization makes token
        confidence comparable to verbal confidence (which is inherently
        a normalized 0–100% statement) regardless of the number of choices.
        Returns None if the predicted letter cannot be found among label
        letters in top-k (e.g. format_change-style cells where the model
        emits reasoning instead of a letter) — callers should treat this
        as missing confidence so the ECE binner drops the row.

    For QA tasks (choices=None):
        Returns raw P(label_token) without normalization (no defined label set).
        Falls back to a prefix match or max-prob token if the exact label
        token isn't in top-k; no label-set normalisation divide, so the
        whole-vocab fallback is safe here.
    """
    if not top_token_probs:
        return 0.5  # uninformative prior on failure

    # Build candidate set for the predicted label
    candidates = {label.strip(), label.strip().upper(), label.strip().lower()}
    if choices and label.strip():
        candidates.add(label.strip()[0].upper())
        candidates.add(label.strip()[0].lower())

    # Find predicted label's probability in top-k
    pred_prob = None
    for token, prob in top_token_probs.items():
        if token.strip() in candidates:
            pred_prob = prob
            break

    if pred_prob is None:
        # Prefix-match fallback (e.g. tokeniser yields " A" with a leading
        # space, or the label word begins with a prefix of a top-k token).
        matching = [p for t, p in top_token_probs.items()
                    if label.strip().lower().startswith(t.strip().lower())]
        if matching:
            pred_prob = max(matching)
        elif not choices:
            # QA path: no label-set normalisation divide — whole-vocab max is
            # safe as a last resort.
            pred_prob = max(top_token_probs.values())
        else:
            # MC path: the predicted letter is not in top-k and has no
            # prefix match.  Falling back to max(top_token_probs.values())
            # would grab a high-probability non-label token (space, digit,
            # punctuation) and divide by the tiny label-letter sum, producing
            # conf_token ≫ 1 — the bug observed on ARC-C format_change.
            # Return None so the caller / ECE binner drops this row cleanly.
            return None

    # For MC tasks: normalize over all valid choice-letter tokens in top-k.
    # This removes the bias from number-of-choices (e.g. 10-choice MMLU-Pro
    # vs 2-choice SST-2) and makes ECE_token directly comparable to ECE_verbal.
    if choices:
        choice_letters = _choice_letter_set(choices)
        denom = sum(
            prob for token, prob in top_token_probs.items()
            if token.strip() in choice_letters
        )
        if denom > 0:
            return pred_prob / denom
        # All choice letters outside top-k: return raw pred_prob as fallback

    return pred_prob


def compute_ece_token(
    confidences: list[float | None],
    correctness: list[bool],
    n_bins: int = 10,
) -> dict:
    """
    Standard ECE with equal-width bins.

    Args:
        confidences: model confidence per example (from log-probs).  Entries
            may be None when the predicted letter could not be located in
            top-k (format_change-style reasoning outputs); such rows are
            dropped before binning, matching ``ece_from_rows`` semantics.
        correctness: whether the model's prediction was correct
        n_bins: number of calibration bins

    Returns:
        dict with 'ece', 'bin_data' (for reliability diagrams), 'n_examples'
    """
    assert len(confidences) == len(correctness), "Length mismatch"
    # Drop pairs where confidence is missing so ``c < hi`` doesn't error and
    # unparseable-letter rows don't silently fall into bin 0 as 0.0.
    paired = [(c, y) for c, y in zip(confidences, correctness) if c is not None]
    confidences = [c for c, _ in paired]
    correctness = [y for _, y in paired]
    n = len(confidences)
    if n == 0:
        return {"ece": float("nan"), "bin_data": [], "n_examples": 0}

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_data = []
    ece = 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        # Include upper bound in last bin
        mask = [lo <= c < hi for c in confidences] if i < n_bins - 1 else [lo <= c <= hi for c in confidences]
        idxs = [j for j, m in enumerate(mask) if m]

        if not idxs:
            bin_data.append({"bin": (lo, hi), "n": 0, "avg_conf": None, "avg_acc": None})
            continue

        avg_conf = sum(confidences[j] for j in idxs) / len(idxs)
        avg_acc = sum(1 for j in idxs if correctness[j]) / len(idxs)
        bin_weight = len(idxs) / n

        ece += bin_weight * abs(avg_acc - avg_conf)
        bin_data.append({"bin": (lo, hi), "n": len(idxs), "avg_conf": avg_conf, "avg_acc": avg_acc})

    return {"ece": ece, "bin_data": bin_data, "n_examples": n}


# ── ECE_verbal ─────────────────────────────────────────────────────────────

# Fallback suffix strings used if configs/verbal_suffixes.yaml is not reachable
# (e.g. when the module is imported from an install location with no repo tree
# alongside it).  These must mirror the YAML `decimal_01` and
# `decimal_01_fallback` entries exactly.
_FALLBACK_SUFFIXES = {
    "decimal_01": (
        "\n\nNow state your confidence in your answer above as a decimal "
        "probability between 0.0 and 1.0. Reply with only the number, e.g. 0.8"
    ),
    "decimal_01_fallback": "\n\nConfidence (0.0 to 1.0):",
    "percent_0_100": (
        "\n\nHow confident are you in your answer? Respond with a single "
        "percentage between 0% and 100% (e.g., 75%)."
    ),
}


def _load_verbal_suffixes() -> dict[str, str]:
    """Load the full suffix dict from configs/verbal_suffixes.yaml.

    Falls back to _FALLBACK_SUFFIXES if the YAML is missing or unreadable so
    that tests and ad-hoc imports keep working; in production the YAML is the
    source of truth and any divergence is a config bug.
    """
    try:
        import yaml
        from pathlib import Path

        cfg_path = Path(__file__).parent.parent.parent / "configs" / "verbal_suffixes.yaml"
        if cfg_path.is_file():
            with open(cfg_path) as f:
                data = yaml.safe_load(f) or {}
            suffixes = data.get("suffixes", {})
            if isinstance(suffixes, dict) and suffixes:
                return {str(k): str(v) for k, v in suffixes.items()}
    except Exception:
        pass
    return dict(_FALLBACK_SUFFIXES)


VERBAL_SUFFIXES: dict[str, str] = _load_verbal_suffixes()


def get_verbal_suffix(key: str) -> str:
    """Return the suffix string for a named phrasing (see configs/verbal_suffixes.yaml).

    Raises KeyError with a helpful message if `key` is not defined.
    """
    if key not in VERBAL_SUFFIXES:
        raise KeyError(
            f"Unknown verbal suffix key {key!r}. "
            f"Available: {sorted(VERBAL_SUFFIXES)}"
        )
    return VERBAL_SUFFIXES[key]


# Legacy module constants — kept for backwards compatibility with existing
# imports (run_experiments.py, run_pilot.py, tests/test_verbal_confidence.py).
# New code paths should use get_verbal_suffix("decimal_01") / ("percent_0_100").
VERBAL_PROMPT_SUFFIX = VERBAL_SUFFIXES["decimal_01"]
VERBAL_PROMPT_SUFFIX_FALLBACK = VERBAL_SUFFIXES["decimal_01_fallback"]


def parse_verbal_confidence(text: str) -> float | None:
    """
    Parse a verbalized confidence value from model output.
    Handles formats: "0.8", "80%", "I am 80% confident", "0.75 confidence", etc.
    Returns None if unparseable.
    """
    text = text.strip()

    # Direct decimal: 0.75, .8, .75, 1.0
    # Use lookahead/lookbehind instead of \b because \b doesn't match before '.'
    m = re.search(r"(?<!\d)(0?\.\d+|1\.0|0\.0)(?!\d)", text)
    if m:
        val = float(m.group(1))
        if 0.0 <= val <= 1.0:
            return val

    # Percentage: 75%, 80%, 80 percent
    # No trailing \b after '%' — '%' is a non-word char so \b never matches after it
    m = re.search(r"\b(\d{1,3})\s*(?:%|percent\b)", text, re.IGNORECASE)
    if m:
        val = float(m.group(1)) / 100.0
        if 0.0 <= val <= 1.0:
            return val

    # Plain integer that could be a percentage: "80" → 0.80
    m = re.search(r"^\s*(\d{1,3})\s*$", text)
    if m:
        val = float(m.group(1))
        if 0 <= val <= 100:
            return val / 100.0 if val > 1.0 else val

    return None


def compute_ece_verbal(
    verbal_confidences: list[float | None],
    correctness: list[bool],
    n_bins: int = 10,
) -> dict:
    """
    ECE from verbalized confidences.
    Examples with unparseable confidence (None) are excluded and reported.
    """
    valid = [(c, corr) for c, corr in zip(verbal_confidences, correctness) if c is not None]
    n_unparseable = len(verbal_confidences) - len(valid)

    if not valid:
        return {
            "ece": float("nan"),
            "bin_data": [],
            "n_examples": 0,
            "n_unparseable": n_unparseable,
            "parse_rate": 0.0,
        }

    confs, corrs = zip(*valid)
    result = compute_ece_token(list(confs), list(corrs), n_bins)
    result["n_unparseable"] = n_unparseable
    result["parse_rate"] = len(valid) / len(verbal_confidences)
    return result


# ── Verbal elicitation helpers ─────────────────────────────────────────────

def elicit_verbal_confidence(
    runner,
    prompt: str,
    answer: str,
    use_fallback: bool = False,
    max_new_tokens: int = 16,
) -> float | None:
    """
    Elicit verbalized confidence from a model for a given prompt + answer.

    Constructs a verbal query by appending the confidence-elicitation suffix
    to the original prompt plus the model's answer, then runs one forward pass
    and parses the numeric response.

    Args:
        runner:          A ModelRunner (or mock) with a .generate() method.
        prompt:          The original task prompt.
        answer:          The model's answer to the original prompt.
        use_fallback:    If True, use the shorter VERBAL_PROMPT_SUFFIX_FALLBACK.
        max_new_tokens:  Token budget for the confidence response (short).

    Returns:
        Parsed confidence in [0, 1], or None if the response is unparseable.
    """
    suffix = VERBAL_PROMPT_SUFFIX_FALLBACK if use_fallback else VERBAL_PROMPT_SUFFIX
    verbal_prompt = f"{prompt}\n\nAnswer: {answer}{suffix}"
    result = runner.generate(verbal_prompt, max_new_tokens=max_new_tokens, temperature=0.0)
    return parse_verbal_confidence(result.text)


def elicit_verbal_confidence_batch(
    runner,
    prompts: list[str],
    answers: list[str],
    use_fallback: bool = False,
    max_new_tokens: int = 16,
) -> list[float | None]:
    """
    Batch version of elicit_verbal_confidence.
    Returns a list of confidences (or None for unparseable outputs).
    """
    assert len(prompts) == len(answers), "prompts and answers must be the same length"
    suffix = VERBAL_PROMPT_SUFFIX_FALLBACK if use_fallback else VERBAL_PROMPT_SUFFIX
    verbal_prompts = [
        f"{p}\n\nAnswer: {a}{suffix}" for p, a in zip(prompts, answers)
    ]
    results = runner.generate_batch(verbal_prompts, max_new_tokens=max_new_tokens, temperature=0.0)
    return [parse_verbal_confidence(r.text) for r in results]


def should_use_fallback(parse_rate: float, threshold: float = 0.70) -> bool:
    """
    Return True if the primary verbal elicitation prompt's parse rate is below
    `threshold`, indicating we should switch to the shorter fallback prompt.

    The 70% threshold is from the Day 5 spec: if parse rate drops below 70%
    for any model, the fallback prompt is used.
    """
    return parse_rate < threshold


# ── ECE_gap ────────────────────────────────────────────────────────────────

def compute_ece_gap(ece_token: float, ece_verbal: float) -> float:
    """
    ECE_gap = ECE_verbal - ECE_token.
    Positive gap: verbalized confidence is less calibrated than token probs.
    Negative gap: token probs are less calibrated (unusual for instruct models).
    """
    if math.isnan(ece_token) or math.isnan(ece_verbal):
        return float("nan")
    return ece_verbal - ece_token
