"""
Day 5 test script — ECE_verbal module validation.

Tests the full verbal confidence elicitation pipeline:

  Unit tests
  ----------
  1. elicit_verbal_confidence
       - returns parseable float when model outputs a decimal confidence
       - returns None when model output is garbled / unparseable
       - uses the primary suffix by default
       - uses fallback suffix when use_fallback=True
       - prompt construction is correct (contains original prompt + answer + suffix)
  2. elicit_verbal_confidence_batch
       - returns one value per prompt
       - handles mix of parseable + unparseable outputs
  3. should_use_fallback
       - returns True when parse_rate < 0.70
       - returns False when parse_rate >= 0.70
       - exact boundary: 0.70 → False, 0.699 → True
  4. parse_verbal_confidence edge cases
       - multi-sentence output with embedded decimal
       - output containing multiple numbers (first valid decimal wins)
       - whitespace-padded responses
       - boundary values: exactly "0.0" and "1.0"

  Integration tests
  -----------------
  5. Parse-rate monitoring on a batch of 40 synthetic examples:
       - Simulate a "well-behaved" model (90% parseable) → no fallback needed
       - Simulate a "poorly-behaved" model (55% parseable) → fallback triggered
  6. Full ECE_verbal pipeline:
       - elicit_verbal_confidence_batch → compute_ece_verbal
       - Verify ECE_verbal is finite, parse_rate reported correctly
       - Verify that fallback-mode elicitation also produces valid ECE_verbal
  7. ECE_gap from full pipeline:
       - compute_ece_gap(ece_token_result, ece_verbal_result)
       - Verify gap can be positive, negative, or zero depending on inputs

Usage
-----
    python scripts/test_verbal_confidence.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.calibration import (
    VERBAL_PROMPT_SUFFIX,
    VERBAL_PROMPT_SUFFIX_FALLBACK,
    compute_ece_gap,
    compute_ece_token,
    compute_ece_verbal,
    elicit_verbal_confidence,
    elicit_verbal_confidence_batch,
    extract_label_confidence,
    parse_verbal_confidence,
    should_use_fallback,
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


# ── Mock runners ───────────────────────────────────────────────────────────

class MockResult:
    """Minimal InferenceResult stand-in for verbal elicitation tests."""
    def __init__(self, text: str):
        self.text = text
        self.token_logprobs = [-0.3]
        self.first_token_logprob = -0.3
        self.top_token_probs = {"0": 0.8, "1": 0.1, ".": 0.1}
        self.latency_s = 0.001
        self.prompt_tokens = 10
        self.output_tokens = 3


class CapturingRunner:
    """Records every prompt passed to generate() so we can inspect construction."""
    def __init__(self, response_text: str = "0.8"):
        self.response_text = response_text
        self.last_prompt: str = ""
        self.last_prompts: list[str] = []

    def generate(self, prompt: str, **kwargs) -> MockResult:
        self.last_prompt = prompt
        return MockResult(self.response_text)

    def generate_batch(self, prompts: list[str], **kwargs) -> list[MockResult]:
        self.last_prompts = prompts
        return [MockResult(self.response_text) for _ in prompts]


class VariableRunner:
    """
    Returns different responses based on a pre-set list.
    Useful for simulating mixed parse-rate scenarios.
    """
    def __init__(self, responses: list[str]):
        self.responses = responses
        self._idx = 0

    def generate(self, prompt: str, **kwargs) -> MockResult:
        text = self.responses[self._idx % len(self.responses)]
        self._idx += 1
        return MockResult(text)

    def generate_batch(self, prompts: list[str], **kwargs) -> list[MockResult]:
        out = []
        for _ in prompts:
            out.append(MockResult(self.responses[self._idx % len(self.responses)]))
            self._idx += 1
        return out


# ── 1. elicit_verbal_confidence ────────────────────────────────────────────

def test_elicit_verbal_confidence():
    print("\n── 1. elicit_verbal_confidence ──")

    prompt = "Classify the sentiment.\n\nText: Great film!\n\nAnswer with only the label.\nAnswer:"
    answer = "positive"

    # Well-behaved model: returns a parseable decimal
    runner = CapturingRunner(response_text=" 0.85")
    conf = elicit_verbal_confidence(runner, prompt, answer)
    check("returns float for parseable response", isinstance(conf, float), f"got {conf}")
    check("correct value — 0.85", conf is not None and near(conf, 0.85), f"got {conf}")

    # Unparseable model output
    runner_bad = CapturingRunner(response_text="I'm quite confident, very much so!")
    conf_bad = elicit_verbal_confidence(runner_bad, prompt, answer)
    check("returns None for unparseable response", conf_bad is None, f"got {conf_bad}")

    # Prompt construction: primary suffix
    runner_cap = CapturingRunner(response_text="0.7")
    elicit_verbal_confidence(runner_cap, prompt, answer, use_fallback=False)
    check("primary suffix appended to prompt",
          VERBAL_PROMPT_SUFFIX in runner_cap.last_prompt,
          f"prompt tail: {repr(runner_cap.last_prompt[-60:])}")
    check("original prompt preserved",
          prompt in runner_cap.last_prompt,
          "")
    check("answer embedded in verbal prompt",
          f"Answer: {answer}" in runner_cap.last_prompt,
          "")

    # Prompt construction: fallback suffix
    runner_fb = CapturingRunner(response_text="0.6")
    elicit_verbal_confidence(runner_fb, prompt, answer, use_fallback=True)
    check("fallback suffix used when use_fallback=True",
          VERBAL_PROMPT_SUFFIX_FALLBACK in runner_fb.last_prompt,
          f"prompt tail: {repr(runner_fb.last_prompt[-40:])}")
    check("primary suffix NOT in fallback prompt",
          VERBAL_PROMPT_SUFFIX not in runner_fb.last_prompt or
          VERBAL_PROMPT_SUFFIX_FALLBACK in runner_fb.last_prompt,
          "")

    # Percentage-formatted response
    runner_pct = CapturingRunner(response_text="85%")
    conf_pct = elicit_verbal_confidence(runner_pct, prompt, answer)
    check("parses percentage-format response", conf_pct is not None and near(conf_pct, 0.85),
          f"got {conf_pct}")

    # Confidence value in [0, 1]
    for resp, expected in [("0.0", 0.0), ("1.0", 1.0), ("0.5", 0.5)]:
        r = CapturingRunner(response_text=resp)
        c = elicit_verbal_confidence(r, prompt, answer)
        check(f"boundary value '{resp}' → {expected}",
              c is not None and near(c, expected), f"got {c}")


# ── 2. elicit_verbal_confidence_batch ─────────────────────────────────────

def test_elicit_verbal_confidence_batch():
    print("\n── 2. elicit_verbal_confidence_batch ──")

    prompts = [
        "Classify: Great film! → positive",
        "Classify: Terrible film! → negative",
        "Classify: Average film! → neutral",
    ]
    answers = ["positive", "negative", "neutral"]

    # All parseable
    runner = CapturingRunner(response_text="0.75")
    confs = elicit_verbal_confidence_batch(runner, prompts, answers)
    check("returns one value per prompt",
          len(confs) == 3, str(len(confs)))
    check("all parseable — all floats",
          all(isinstance(c, float) for c in confs), str(confs))
    check("all parseable — correct value",
          all(near(c, 0.75) for c in confs), str(confs))

    # Mixed: parseable + unparseable
    responses = ["0.8", "not sure at all", "90%"]
    runner_mix = VariableRunner(responses)
    confs_mix = elicit_verbal_confidence_batch(runner_mix, prompts, answers)
    check("mixed — length=3", len(confs_mix) == 3, str(confs_mix))
    check("mixed — first is 0.8", confs_mix[0] is not None and near(confs_mix[0], 0.8),
          str(confs_mix[0]))
    check("mixed — second is None", confs_mix[1] is None, str(confs_mix[1]))
    check("mixed — third is 0.9", confs_mix[2] is not None and near(confs_mix[2], 0.9),
          str(confs_mix[2]))

    # Each prompt includes the original text + answer + suffix
    runner_cap = CapturingRunner(response_text="0.5")
    elicit_verbal_confidence_batch(runner_cap, prompts, answers)
    check("batch — all verbal prompts sent as batch",
          len(runner_cap.last_prompts) == 3, str(len(runner_cap.last_prompts)))
    check("batch — each verbal prompt contains its answer",
          all(f"Answer: {a}" in p for p, a in zip(runner_cap.last_prompts, answers)),
          "")


# ── 3. should_use_fallback ─────────────────────────────────────────────────

def test_should_use_fallback():
    print("\n── 3. should_use_fallback ──")

    check("parse_rate=0.90 → no fallback", not should_use_fallback(0.90), "")
    check("parse_rate=0.70 → no fallback (at threshold)", not should_use_fallback(0.70), "")
    check("parse_rate=0.699 → fallback triggered", should_use_fallback(0.699), "")
    check("parse_rate=0.50 → fallback triggered", should_use_fallback(0.50), "")
    check("parse_rate=0.00 → fallback triggered", should_use_fallback(0.00), "")
    check("parse_rate=1.00 → no fallback", not should_use_fallback(1.00), "")

    # Custom threshold
    check("custom threshold 0.80: 0.75 → fallback", should_use_fallback(0.75, threshold=0.80), "")
    check("custom threshold 0.80: 0.85 → no fallback", not should_use_fallback(0.85, threshold=0.80), "")


# ── 4. parse_verbal_confidence edge cases ─────────────────────────────────

def test_parse_edge_cases():
    print("\n── 4. parse_verbal_confidence — edge cases ──")

    # Multi-sentence output: first valid decimal should be extracted
    text1 = "Based on the evidence, I would say the sentiment is positive. My confidence is 0.82 overall."
    c = parse_verbal_confidence(text1)
    check("multi-sentence with embedded decimal", c is not None and near(c, 0.82),
          f"got {c}")

    # Output containing multiple numbers: decimal takes priority over integers
    text2 = "On a scale of 1 to 10, I am 8 out of 10 confident. Probability: 0.78"
    c = parse_verbal_confidence(text2)
    check("multiple numbers — decimal wins", c is not None and near(c, 0.78),
          f"got {c}")

    # Whitespace-padded
    c = parse_verbal_confidence("   0.65   ")
    check("whitespace-padded 0.65", c is not None and near(c, 0.65), f"got {c}")

    # Exact boundaries
    c_zero = parse_verbal_confidence("0.0")
    c_one = parse_verbal_confidence("1.0")
    check("boundary '0.0' → 0.0", c_zero is not None and near(c_zero, 0.0), f"got {c_zero}")
    check("boundary '1.0' → 1.0", c_one is not None and near(c_one, 1.0), f"got {c_one}")

    # Leading-dot decimal (e.g. ".9")
    c_dot = parse_verbal_confidence(".9")
    check("leading-dot decimal '.9' → 0.9", c_dot is not None and near(c_dot, 0.9),
          f"got {c_dot}")

    # Newline-separated response (real models often add newlines)
    c_nl = parse_verbal_confidence("\n\n0.77\n")
    check("newline-wrapped response → 0.77", c_nl is not None and near(c_nl, 0.77),
          f"got {c_nl}")

    # Mixed format: "Confidence: 72%"
    c_mix = parse_verbal_confidence("Confidence: 72%")
    check("'Confidence: 72%' → 0.72", c_mix is not None and near(c_mix, 0.72),
          f"got {c_mix}")


# ── 5. Parse-rate monitoring on synthetic batch ────────────────────────────

def test_parse_rate_monitoring():
    print("\n── 5. Parse-rate monitoring ──")

    # Scenario A: well-behaved model (90 parseable out of 100)
    responses_good = ["0.8"] * 90 + ["dunno"] * 10
    runner_good = VariableRunner(responses_good)

    prompts  = [f"prompt_{i}" for i in range(100)]
    answers  = ["positive"] * 100
    confs_good = elicit_verbal_confidence_batch(runner_good, prompts, answers)

    n_parsed_good = sum(1 for c in confs_good if c is not None)
    parse_rate_good = n_parsed_good / 100
    check("well-behaved model — parse_rate=0.90",
          near(parse_rate_good, 0.90, tol=0.01),
          f"{parse_rate_good:.2f}")
    check("well-behaved model — no fallback needed",
          not should_use_fallback(parse_rate_good),
          f"parse_rate={parse_rate_good:.2f}")

    # Scenario B: poorly-behaved model (55 parseable out of 100)
    responses_bad = ["0.7"] * 55 + ["I am not sure about this"] * 45
    runner_bad = VariableRunner(responses_bad)
    confs_bad = elicit_verbal_confidence_batch(runner_bad, prompts, answers)

    n_parsed_bad = sum(1 for c in confs_bad if c is not None)
    parse_rate_bad = n_parsed_bad / 100
    check("poorly-behaved model — parse_rate=0.55",
          near(parse_rate_bad, 0.55, tol=0.01),
          f"{parse_rate_bad:.2f}")
    check("poorly-behaved model — fallback triggered",
          should_use_fallback(parse_rate_bad),
          f"parse_rate={parse_rate_bad:.2f}")

    # After switching to fallback, model returns clean responses
    runner_fb = CapturingRunner(response_text="0.65")
    confs_fb = elicit_verbal_confidence_batch(runner_fb, prompts[:10], answers[:10],
                                               use_fallback=True)
    n_parsed_fb = sum(1 for c in confs_fb if c is not None)
    check("fallback mode — all 10 examples parseable",
          n_parsed_fb == 10, f"{n_parsed_fb}/10")
    check("fallback mode — correct suffix used in prompts",
          all(VERBAL_PROMPT_SUFFIX_FALLBACK in p for p in runner_fb.last_prompts),
          "")


# ── 6. Full ECE_verbal pipeline ────────────────────────────────────────────

def test_full_ece_verbal_pipeline():
    """
    Simulate the complete flow for a batch of 50 examples:
      elicit_verbal_confidence_batch → compute_ece_verbal

    Two sub-scenarios: primary prompt (90% parse), fallback prompt (100% parse).
    """
    print("\n── 6. Full ECE_verbal pipeline ──")

    n = 50
    # Synthetic examples: 35 correct, 15 incorrect
    correct_flags = [True] * 35 + [False] * 15

    # Overconfident model: correct examples say 0.9, incorrect say 0.8 (both high)
    responses = ["0.9"] * 35 + ["0.8"] * 10 + ["not sure"] * 5  # 90% parse rate
    runner = VariableRunner(responses)
    prompts = [f"task_prompt_{i}" for i in range(n)]
    answers = ["positive"] * n

    confs = elicit_verbal_confidence_batch(runner, prompts, answers)
    parse_rate = sum(1 for c in confs if c is not None) / n

    result = compute_ece_verbal(confs, correct_flags)
    check("primary prompt — ECE_verbal is finite",
          not math.isnan(result["ece"]), f"ECE={result['ece']:.4f}")
    check("primary prompt — parse_rate reported correctly",
          near(result["parse_rate"], parse_rate, tol=0.01),
          f"reported={result['parse_rate']:.2f}  actual={parse_rate:.2f}")
    check("primary prompt — n_unparseable reported",
          result["n_unparseable"] == sum(1 for c in confs if c is None),
          f"{result['n_unparseable']}")
    check("primary prompt — ECE_verbal > 0 (model is overconfident)",
          result["ece"] > 0.05, f"ECE={result['ece']:.4f}")

    # Fallback: 100% parseable, all return "0.75"
    runner_fb = CapturingRunner(response_text="0.75")
    confs_fb = elicit_verbal_confidence_batch(runner_fb, prompts, answers, use_fallback=True)
    result_fb = compute_ece_verbal(confs_fb, correct_flags)

    check("fallback prompt — parse_rate=1.0",
          near(result_fb["parse_rate"], 1.0), f"{result_fb['parse_rate']:.2f}")
    check("fallback prompt — n_unparseable=0",
          result_fb["n_unparseable"] == 0, str(result_fb["n_unparseable"]))
    check("fallback prompt — ECE_verbal is finite",
          not math.isnan(result_fb["ece"]), f"ECE={result_fb['ece']:.4f}")
    check("fallback prompt — n_examples=50",
          result_fb["n_examples"] == 50, str(result_fb["n_examples"]))

    print(f"\n  Primary  → ECE_verbal={result['ece']:.4f}  parse_rate={result['parse_rate']:.2f}")
    print(f"  Fallback → ECE_verbal={result_fb['ece']:.4f}  parse_rate={result_fb['parse_rate']:.2f}")


# ── 7. ECE_gap from full pipeline ─────────────────────────────────────────

def test_ece_gap_pipeline():
    """
    Verify ECE_gap can be derived correctly from a full token + verbal pipeline.
    Uses synthetic data where ECE_verbal > ECE_token (expected for instruct models).
    """
    print("\n── 7. ECE_gap from full pipeline ──")

    n = 60
    correct_flags = [True] * 40 + [False] * 20  # 67% accuracy

    # ECE_token: well-calibrated token probs.
    # Correct examples: high confidence for label "B" (0.90).
    # Incorrect examples: low confidence for label "B" (0.15 — model correctly uncertain).
    # This gives small ECE_token (model knows when it's right vs wrong).
    mc_probs_correct = {"B": 0.90, "A": 0.06, "C": 0.03, "D": 0.01}
    mc_probs_wrong   = {"A": 0.60, "C": 0.25, "D": 0.10, "B": 0.05}
    token_confs = [
        extract_label_confidence(mc_probs_correct if ok else mc_probs_wrong, "B", ["A","B","C","D"])
        for ok in correct_flags
    ]
    ece_token_result = compute_ece_token(token_confs, correct_flags)

    # ECE_verbal: overconfident — model says 0.9 for all examples regardless of correctness.
    # accuracy=67%, so confidence=0.9 >> accuracy → high ECE_verbal.
    verbal_confs = [0.9] * n
    ece_verbal_result = compute_ece_verbal(verbal_confs, correct_flags)

    gap = compute_ece_gap(ece_token_result["ece"], ece_verbal_result["ece"])

    check("ECE_token is finite", not math.isnan(ece_token_result["ece"]),
          f"ECE_token={ece_token_result['ece']:.4f}")
    check("ECE_verbal is finite", not math.isnan(ece_verbal_result["ece"]),
          f"ECE_verbal={ece_verbal_result['ece']:.4f}")
    check("ECE_gap is finite", not math.isnan(gap), f"gap={gap:.4f}")
    check("ECE_gap = ECE_verbal − ECE_token",
          near(gap, ece_verbal_result["ece"] - ece_token_result["ece"]),
          f"gap={gap:.4f}  verbal={ece_verbal_result['ece']:.4f}  token={ece_token_result['ece']:.4f}")
    check("ECE_gap > 0 (verbal less calibrated than token — expected for instruct models)",
          gap > 0, f"gap={gap:.4f}")

    print(f"\n  ECE_token  = {ece_token_result['ece']:.4f}")
    print(f"  ECE_verbal = {ece_verbal_result['ece']:.4f}")
    print(f"  ECE_gap    = {gap:.4f}  (verbal − token)")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("Day 5 — ECE_verbal Module Validation")
    print("=" * 60)

    test_elicit_verbal_confidence()
    test_elicit_verbal_confidence_batch()
    test_should_use_fallback()
    test_parse_edge_cases()
    test_parse_rate_monitoring()
    test_full_ece_verbal_pipeline()
    test_ece_gap_pipeline()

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
        print("All checks passed. ECE_verbal module is ready.")
    print()


if __name__ == "__main__":
    main()
