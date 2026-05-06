"""
Task-specific correctness metrics.

MC tasks (classification / reasoning)
--------------------------------------
Exact letter match: the model's prediction is correct if it starts with the
gold label letter (case-insensitive). For chain-of-thought outputs the last
non-empty line is also checked, since the model may reason before stating
the final answer letter.

QA tasks (squad2, triviaqa)
----------------------------
Token-F1 >= 0.5, following the standard SQuAD evaluation protocol:

  1. Normalize both gold and predicted text:
       - lowercase
       - remove punctuation
       - remove English articles (a, an, the)
       - collapse whitespace
  2. Compute token overlap F1 between the normalized token lists.
  3. Prediction is "correct" if F1 >= 0.5.

For TriviaQA the Example.metadata["aliases"] list is also checked — a
prediction that matches any accepted alias at F1 >= 0.5 is correct.

Why not substring matching?
  The old approach (`gold.lower() in pred.lower()`) counted a prediction of
  "The answer is Paris, France and also Berlin" as correct for gold="Paris".
  Token-F1 penalises long, hallucinated predictions because precision drops.
  It also handles partial matches ("New York" vs "New York City") better than
  exact substring.

ECE_token limitations for QA
------------------------------
For open-ended QA tasks, ECE_token uses the probability of the *first
generated token* as a proxy for the model's generation confidence. This is
a deliberate approximation:

  - Advantage: single scalar, comparable across tasks, derived from real
    model log-probs without extra inference.
  - Limitation: the first token's probability reflects certainty about the
    start of the answer (e.g. whether to begin with "The" vs "It") more
    than certainty about the full answer string. ECE_token for QA should
    therefore be treated as a *coarse* calibration signal, not a precise one.

  The paper should not make strong calibration claims for QA tasks from
  ECE_token alone. ECE_verbal is more interpretable for QA because it asks
  the model to state its confidence after producing the full answer.
"""

from __future__ import annotations

import string


# ── Normalisation ──────────────────────────────────────────────────────────

_ARTICLES = {"a", "an", "the"}


def normalize_answer(text: str) -> list[str]:
    """
    Normalise a QA answer and return a list of tokens.

    Steps: lowercase → strip punctuation → remove articles → split.
    Matches the SQuAD 2.0 official evaluation script normalization.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in _ARTICLES]


# ── Token F1 ───────────────────────────────────────────────────────────────

def token_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    """
    Compute token-overlap F1 between two token lists.

    Uses set intersection (each unique token counted once), consistent with
    the SQuAD evaluation convention.
    """
    if not pred_tokens or not gold_tokens:
        # Both empty → perfect match; one empty → zero recall/precision
        return 1.0 if pred_tokens == gold_tokens else 0.0

    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    common = pred_set & gold_set

    if not common:
        return 0.0

    precision = len(common) / len(pred_set)
    recall = len(common) / len(gold_set)
    return 2 * precision * recall / (precision + recall)


# ── Correctness ────────────────────────────────────────────────────────────

_F1_THRESHOLD = 0.5   # token-F1 threshold for QA correctness


def is_correct_qa(
    pred_text: str,
    gold_label: str,
    aliases: list[str] | None = None,
) -> bool:
    """
    QA correctness: token-F1 >= 0.5 against gold label or any accepted alias.

    Args:
        pred_text:  Raw model prediction (may include preamble).
        gold_label: Primary gold answer string.
        aliases:    Additional accepted answers (TriviaQA alias list, etc.).
                    May be None or empty.
    """
    pred_tokens = normalize_answer(pred_text)

    # Check primary gold label
    if token_f1(pred_tokens, normalize_answer(gold_label)) >= _F1_THRESHOLD:
        return True

    # Check aliases
    for alias in (aliases or []):
        if token_f1(pred_tokens, normalize_answer(alias)) >= _F1_THRESHOLD:
            return True

    return False


def is_correct_mc(pred_text: str, gold_label: str) -> bool:
    """
    MC correctness: prediction starts with the gold label letter (A/B/C/D).

    For chain-of-thought outputs the last non-empty line is also checked.
    """
    pred = pred_text.strip()
    lbl = gold_label.strip()

    if pred.upper().startswith(lbl.upper()):
        return True

    lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
    return bool(lines) and lines[-1].upper().startswith(lbl.upper())
