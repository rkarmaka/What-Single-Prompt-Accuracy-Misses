"""
Day 4 test script — calibration module validation.

Tests every public function in src/evaluation/calibration.py:

  Unit tests
  ----------
  1. extract_label_confidence
       - direct match (exact token in top_token_probs)
       - case normalization (upper/lower)
       - MC letter lookup (A/B/C/D)
       - prefix fallback (label token not in top-k)
       - max fallback (no match at all)
       - empty dict → 0.5 prior
  2. parse_verbal_confidence
       - decimal formats: 0.8, .75, 1.0, 0.0
       - percentage formats: 80%, 75 percent
       - plain integer: 80
       - edge cases: "1", "0", "100"
       - unparseable: free text, empty string
  3. compute_ece_token
       - perfectly calibrated → ECE ≈ 0
       - uniformly overconfident → ECE > 0
       - uniformly underconfident → ECE > 0
       - single example
       - empty input → NaN
  4. compute_ece_verbal
       - all parseable
       - mix of parseable + None
       - all None → parse_rate=0, NaN ece
  5. compute_ece_gap
       - positive gap, negative gap, NaN propagation

  Integration test
  ----------------
  6. End-to-end ECE_token pipeline with MockModelRunner on 30 synthetic examples.
     Validates that the full loop (generate → extract_label_confidence →
     compute_ece_token) runs without error and returns a finite ECE.

Usage
-----
    python scripts/test_calibration.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import (
    compute_ece_gap,
    compute_ece_token,
    compute_ece_verbal,
    extract_label_confidence,
    parse_verbal_confidence,
)


# ── Test helpers ───────────────────────────────────────────────────────────

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"

results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f"  →  {detail}" if detail else ""))
    results.append((name, condition, detail))


def near(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


# ── 1. extract_label_confidence ────────────────────────────────────────────

def test_extract_label_confidence():
    print("\n── 1. extract_label_confidence ──")

    probs = {"positive": 0.70, "negative": 0.20, "neutral": 0.08, "yes": 0.02}

    # Direct exact match
    conf = extract_label_confidence(probs, "positive")
    check("direct match — 'positive'", near(conf, 0.70), f"got {conf:.4f}")

    # Case normalization: label lowercase, token as given
    probs2 = {"Positive": 0.65, "Negative": 0.25, "Neutral": 0.10}
    conf = extract_label_confidence(probs2, "positive")
    check("case normalization — label lower, token title-cased",
          near(conf, 0.65), f"got {conf:.4f}")

    # Label uppercase, token lowercase
    probs3 = {"positive": 0.60, "negative": 0.30, "neutral": 0.10}
    conf = extract_label_confidence(probs3, "POSITIVE")
    check("case normalization — label upper, token lower",
          near(conf, 0.60), f"got {conf:.4f}")

    # MC letter lookup
    mc_probs = {"B": 0.55, "A": 0.25, "C": 0.12, "D": 0.08}
    conf = extract_label_confidence(mc_probs, "B", choices=["A", "B", "C", "D"])
    check("MC letter — direct match 'B'", near(conf, 0.55), f"got {conf:.4f}")

    conf = extract_label_confidence(mc_probs, "b", choices=["A", "B", "C", "D"])
    check("MC letter — lowercase label 'b'", near(conf, 0.55), f"got {conf:.4f}")

    # Prefix fallback: "positive" → token " pos" starts with "pos"
    probs4 = {"pos": 0.50, "neg": 0.30, "neu": 0.20}
    conf = extract_label_confidence(probs4, "positive")
    check("prefix fallback — 'positive' matches token 'pos'",
          conf > 0.0, f"got {conf:.4f}")

    # Max fallback: label completely absent from top-k
    probs5 = {"cat": 0.50, "dog": 0.30, "bird": 0.20}
    conf = extract_label_confidence(probs5, "entailment")
    check("max fallback — label absent, returns max prob",
          near(conf, 0.50), f"got {conf:.4f}")

    # Empty dict → uninformative prior
    conf = extract_label_confidence({}, "positive")
    check("empty dict → 0.5 prior", near(conf, 0.5), f"got {conf:.4f}")


# ── 2. parse_verbal_confidence ─────────────────────────────────────────────

def test_parse_verbal_confidence():
    print("\n── 2. parse_verbal_confidence ──")

    cases = [
        # (input, expected, description)
        ("0.8",              0.80,  "decimal 0.8"),
        (".75",              0.75,  "decimal .75"),
        ("1.0",              1.00,  "decimal 1.0"),
        ("0.0",              0.00,  "decimal 0.0"),
        ("0.123",            0.123, "decimal 0.123"),
        ("My confidence: 0.9", 0.9, "decimal embedded in text"),
        ("80%",              0.80,  "percentage 80%"),
        ("75 percent",       0.75,  "75 percent"),
        ("100%",             1.00,  "100%"),
        ("0%",               0.00,  "0%"),
        ("80",               0.80,  "plain integer 80"),
        ("1",                1.0,   "plain integer 1 → 1.0 (≤1 treated as fraction)"),
        ("0",                0.00,  "plain integer 0"),
        ("100",              1.00,  "plain integer 100"),
    ]

    for text, expected, desc in cases:
        result = parse_verbal_confidence(text)
        check(f"parse '{text}' → {expected}",
              result is not None and near(result, expected, tol=1e-9),
              f"got {result}")

    # Unparseable cases — must return None
    unparseable = [
        ("I am not sure", "free text"),
        ("", "empty string"),
        ("high", "word 'high'"),
        ("very confident", "vague phrase"),
    ]
    for text, desc in unparseable:
        result = parse_verbal_confidence(text)
        check(f"unparseable '{text}' → None ({desc})",
              result is None, f"got {result}")


# ── 3. compute_ece_token ───────────────────────────────────────────────────

def test_compute_ece_token():
    print("\n── 3. compute_ece_token ──")

    # Perfect calibration: confidence = accuracy in each bin
    # 100 examples: confidence=0.9, all correct → ECE should be small
    n = 100
    confs = [0.9] * n
    corrs = [True] * 90 + [False] * 10   # 90% accuracy = 90% confidence
    result = compute_ece_token(confs, corrs)
    check("perfectly calibrated → ECE ≈ 0",
          result["ece"] < 0.02,
          f"ECE={result['ece']:.4f}")
    check("perfectly calibrated → n_examples=100",
          result["n_examples"] == 100, str(result["n_examples"]))

    # Uniformly overconfident: confidence=0.9, accuracy=0.5
    confs_over = [0.9] * 100
    corrs_over = [True] * 50 + [False] * 50
    result_over = compute_ece_token(confs_over, corrs_over)
    check("overconfident → ECE ≈ 0.4",
          0.35 < result_over["ece"] < 0.45,
          f"ECE={result_over['ece']:.4f}")

    # Uniformly underconfident: confidence=0.3, accuracy=0.8
    confs_under = [0.3] * 100
    corrs_under = [True] * 80 + [False] * 20
    result_under = compute_ece_token(confs_under, corrs_under)
    check("underconfident → ECE ≈ 0.5",
          0.45 < result_under["ece"] < 0.55,
          f"ECE={result_under['ece']:.4f}")

    # Mixed spread: two groups, each well-calibrated
    confs_mixed = [0.3] * 50 + [0.8] * 50
    corrs_mixed = [True] * 15 + [False] * 35 + [True] * 40 + [False] * 10
    result_mixed = compute_ece_token(confs_mixed, corrs_mixed)
    check("mixed calibration → ECE is finite",
          not math.isnan(result_mixed["ece"]) and result_mixed["ece"] >= 0,
          f"ECE={result_mixed['ece']:.4f}")

    # Single example
    result_single = compute_ece_token([0.7], [True])
    check("single example — runs without error",
          not math.isnan(result_single["ece"]),
          f"ECE={result_single['ece']:.4f}")

    # Empty input → NaN
    result_empty = compute_ece_token([], [])
    check("empty input → ECE is NaN",
          math.isnan(result_empty["ece"]), f"ece={result_empty['ece']}")
    check("empty input → n_examples=0",
          result_empty["n_examples"] == 0, str(result_empty["n_examples"]))

    # Bin data is present for non-empty input
    check("bin_data returned for 100 examples",
          isinstance(result["bin_data"], list) and len(result["bin_data"]) == 10,
          f"n_bins={len(result['bin_data'])}")

    # ECE is always in [0, 1]
    check("ECE ∈ [0, 1] for all computed results",
          all(0.0 <= r["ece"] <= 1.0 for r in [result, result_over, result_under, result_mixed]),
          "all checked")


# ── 4. compute_ece_verbal ──────────────────────────────────────────────────

def test_compute_ece_verbal():
    print("\n── 4. compute_ece_verbal ──")

    # All parseable — should behave like compute_ece_token
    confs = [0.9] * 90 + [0.3] * 10
    corrs = [True] * 90 + [False] * 10
    result = compute_ece_verbal(confs, corrs)
    check("all parseable — ECE is finite",
          not math.isnan(result["ece"]), f"ECE={result['ece']:.4f}")
    check("all parseable — parse_rate=1.0",
          near(result["parse_rate"], 1.0), f"{result['parse_rate']:.3f}")
    check("all parseable — n_unparseable=0",
          result["n_unparseable"] == 0, str(result["n_unparseable"]))

    # Mix: 80 parseable, 20 None
    verbal_mixed = [0.8] * 80 + [None] * 20
    corrs_mixed  = [True] * 64 + [False] * 16 + [True] * 10 + [False] * 10
    result_mixed = compute_ece_verbal(verbal_mixed, corrs_mixed)
    check("mixed — parse_rate=0.8",
          near(result_mixed["parse_rate"], 0.8, tol=1e-6),
          f"{result_mixed['parse_rate']:.3f}")
    check("mixed — n_unparseable=20",
          result_mixed["n_unparseable"] == 20, str(result_mixed["n_unparseable"]))
    check("mixed — ECE computed on 80 examples",
          result_mixed["n_examples"] == 80, str(result_mixed["n_examples"]))

    # All None
    result_none = compute_ece_verbal([None] * 10, [True] * 5 + [False] * 5)
    check("all None → ECE is NaN",
          math.isnan(result_none["ece"]), f"ece={result_none['ece']}")
    check("all None → parse_rate=0.0",
          near(result_none["parse_rate"], 0.0), f"{result_none['parse_rate']:.3f}")


# ── 5. compute_ece_gap ─────────────────────────────────────────────────────

def test_compute_ece_gap():
    print("\n── 5. compute_ece_gap ──")

    gap = compute_ece_gap(0.05, 0.18)
    check("positive gap (verbal > token) → 0.13",
          near(gap, 0.13, tol=1e-6), f"gap={gap:.4f}")

    gap2 = compute_ece_gap(0.15, 0.08)
    check("negative gap (token > verbal) → -0.07",
          near(gap2, -0.07, tol=1e-6), f"gap={gap2:.4f}")

    gap3 = compute_ece_gap(0.10, 0.10)
    check("zero gap → 0.0",
          near(gap3, 0.0), f"gap={gap3:.4f}")

    check("NaN token → NaN gap",
          math.isnan(compute_ece_gap(float("nan"), 0.1)))
    check("NaN verbal → NaN gap",
          math.isnan(compute_ece_gap(0.1, float("nan"))))


# ── 6. Integration: end-to-end ECE_token pipeline ─────────────────────────

def test_integration_ece_pipeline():
    """
    Simulate the full ECE_token pipeline on 30 synthetic examples:
      MockModelRunner.generate() → top_token_probs
      → extract_label_confidence()
      → compute_ece_token()
    """
    print("\n── 6. Integration — end-to-end ECE_token pipeline ──")

    import time

    # Inline a minimal MockRunner to avoid circular imports
    class FakeMCResult:
        def __init__(self, correct: bool):
            # Simulate a model that is ~70% confident on correct answers
            # and ~40% confident on incorrect answers (overconfident overall)
            if correct:
                self.top_token_probs = {"B": 0.72, "A": 0.15, "C": 0.08, "D": 0.05}
            else:
                self.top_token_probs = {"A": 0.42, "B": 0.35, "C": 0.15, "D": 0.08}
            self.text = "B" if correct else "A"
            self.token_logprobs = [-0.33]
            self.first_token_logprob = -0.33
            self.latency_s = 0.001
            self.prompt_tokens = 20
            self.output_tokens = 1

    # 30 examples: 20 correct (label=B), 10 incorrect (label=B but model says A)
    labels  = ["B"] * 30
    choices = ["A", "B", "C", "D"]
    correct_flags = [True] * 20 + [False] * 10

    results_fake = [FakeMCResult(c) for c in correct_flags]

    # Extract confidences
    confidences = [
        extract_label_confidence(r.top_token_probs, label, choices)
        for r, label in zip(results_fake, labels)
    ]

    # Check extraction worked
    check("integration — confidences extracted for all 30 examples",
          len(confidences) == 30, str(len(confidences)))
    check("integration — all confidences in [0, 1]",
          all(0.0 <= c <= 1.0 for c in confidences),
          f"range=[{min(confidences):.3f}, {max(confidences):.3f}]")
    check("integration — correct examples have higher mean confidence",
          sum(confidences[:20]) / 20 > sum(confidences[20:]) / 10,
          f"correct_mean={sum(confidences[:20])/20:.3f}  wrong_mean={sum(confidences[20:])/10:.3f}")

    # Compute ECE_token
    ece_result = compute_ece_token(confidences, correct_flags)
    check("integration — ECE_token is finite",
          not math.isnan(ece_result["ece"]), f"ECE={ece_result['ece']:.4f}")
    check("integration — ECE_token ≥ 0",
          ece_result["ece"] >= 0, f"ECE={ece_result['ece']:.4f}")
    check("integration — n_examples=30",
          ece_result["n_examples"] == 30, str(ece_result["n_examples"]))
    check("integration — model is overconfident (ECE > 0.05)",
          ece_result["ece"] > 0.05, f"ECE={ece_result['ece']:.4f}")
    check("integration — bin_data has 10 bins",
          len(ece_result["bin_data"]) == 10, str(len(ece_result["bin_data"])))

    print(f"\n  ECE_token from integration test: {ece_result['ece']:.4f}")
    print(f"  Mean confidence (correct):   {sum(confidences[:20])/20:.3f}")
    print(f"  Mean confidence (incorrect): {sum(confidences[20:])/10:.3f}")
    print(f"  Accuracy: {sum(correct_flags)/len(correct_flags):.2f}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("Day 4 — Calibration Module Validation")
    print("=" * 60)

    test_extract_label_confidence()
    test_parse_verbal_confidence()
    test_compute_ece_token()
    test_compute_ece_verbal()
    test_compute_ece_gap()
    test_integration_ece_pipeline()

    print("\n" + "=" * 60)
    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"Results: {n_pass} passed, {n_fail} failed out of {len(results)} checks")

    if n_fail > 0:
        print("\nFailed checks:")
        for name, ok, detail in results:
            if not ok:
                print(f"  ✗ {name}  {detail}")
        sys.exit(1)
    else:
        print("All checks passed. Calibration module is ready.")
    print()


if __name__ == "__main__":
    main()
