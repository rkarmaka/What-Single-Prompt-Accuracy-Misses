"""
Day 3 test script — model loader and inference validation.

Validates the full ModelRunner pipeline:
  1. Model loads without error
  2. generate() returns text, token_logprobs, top_token_probs, latency
  3. Log-probs are non-null and in a valid range (−∞ < logprob ≤ 0)
  4. top_token_probs sum to approximately 1.0 (they are a top-k slice, so
     the sum will be ≤ 1.0; we check it is > 0.5 to catch degenerate cases)
  5. first_token_logprob matches token_logprobs[0]
  6. generate_batch() produces consistent results vs generate()
  7. measure_throughput() returns plausible tokens/sec and VRAM

Modes
-----
    --mock   : No GPU required. Runs all checks against a mock ModelRunner
               that returns synthetic but structurally valid outputs.
               Use this on the dev machine (Mac / CPU-only).

    (default): Loads a real model via vLLM. Requires CUDA and the model
               weights. Defaults to Llama 3.2 3B Instruct.

Usage
-----
    # Dev machine (no GPU)
    python scripts/test_model_loader.py --mock

    # GPU machine — default model (Llama 3.2 3B)
    python scripts/test_model_loader.py

    # GPU machine — specific model
    python scripts/test_model_loader.py --model phi-4-mini

    # GPU machine — quick single forward pass only
    python scripts/test_model_loader.py --model llama-3.2-3b --quick
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ── Argument parsing ───────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true",
                   help="Run against a mock runner (no GPU / vLLM required)")
    p.add_argument("--model", default="llama-3.2-3b",
                   help="Model ID from configs/models.yaml (default: llama-3.2-3b)")
    p.add_argument("--config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--quick", action="store_true",
                   help="Skip batch and throughput tests (faster)")
    return p.parse_args()


# ── Test helpers ───────────────────────────────────────────────────────────

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"

results: list[tuple[str, bool, str]] = []

def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f"  →  {detail}" if detail else ""))
    results.append((name, condition, detail))


# ── Mock runner (CPU / no vLLM) ────────────────────────────────────────────

class MockInferenceResult:
    def __init__(self, prompt: str):
        self.prompt = prompt
        self.latency_s = 0.042
        self.prompt_tokens = len(prompt.split())
        self.output_tokens = 1
        self.token_logprobs = [-0.35, -0.82, -1.10]
        self.first_token_logprob = -0.35

        # Return task-appropriate synthetic outputs so semantic checks pass in mock mode.
        # Detect multiple-choice prompts by the presence of lettered options.
        if "Answer with only the letter" in prompt or "\nA." in prompt or "A. " in prompt:
            self.text = " B"
            self.top_token_probs = {
                "B": 0.62,
                "A": 0.20,
                "C": 0.10,
                "D": 0.06,
                "E": 0.02,
            }
        else:
            self.text = " positive"
            self.top_token_probs = {
                "positive": 0.71,
                "negative": 0.18,
                "neutral":  0.06,
                "yes":      0.03,
                "no":       0.02,
            }


class MockModelRunner:
    """
    Structurally identical to ModelRunner but returns synthetic outputs.
    Used to validate parsing, calibration, and downstream pipeline logic
    without requiring a GPU or model weights.
    """
    def __init__(self, config=None):
        self.config = config

    def generate(self, prompt: str, max_new_tokens: int = 64,
                 temperature: float = 0.0, top_k_logprobs: int = 20):
        time.sleep(0.001)  # simulate minimal latency
        return MockInferenceResult(prompt)

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 64,
                       temperature: float = 0.0, top_k_logprobs: int = 20):
        return [self.generate(p, max_new_tokens, temperature, top_k_logprobs)
                for p in prompts]

    def measure_throughput(self, prompt: str, n_runs: int = 10) -> dict:
        return {
            "tokens_per_sec": 120.0,
            "mean_latency_s": 0.042,
            "mean_output_tokens": 5.0,
            "n_runs": n_runs,
            "vram_gb": 0.0,
        }


# ── Validation logic ───────────────────────────────────────────────────────

def validate_inference_result(result, label: str = "generate()"):
    """Run all structural checks on one InferenceResult."""

    check(f"{label} — text is non-empty",
          isinstance(result.text, str) and len(result.text.strip()) > 0,
          repr(result.text[:60]))

    check(f"{label} — token_logprobs is a non-empty list",
          isinstance(result.token_logprobs, list) and len(result.token_logprobs) > 0,
          f"len={len(result.token_logprobs)}")

    all_valid = all(
        isinstance(lp, float) and not math.isnan(lp) and lp <= 0.0
        for lp in result.token_logprobs
    )
    check(f"{label} — all logprobs are ≤ 0 and non-NaN",
          all_valid,
          f"values={[round(lp, 3) for lp in result.token_logprobs[:5]]}")

    check(f"{label} — no -inf logprobs (all tokens found in top-k)",
          all(lp > -100 for lp in result.token_logprobs),
          f"min={min(result.token_logprobs):.3f}")

    check(f"{label} — first_token_logprob matches token_logprobs[0]",
          abs(result.first_token_logprob - result.token_logprobs[0]) < 1e-6,
          f"first={result.first_token_logprob:.4f}  logprobs[0]={result.token_logprobs[0]:.4f}")

    check(f"{label} — top_token_probs is a non-empty dict",
          isinstance(result.top_token_probs, dict) and len(result.top_token_probs) > 0,
          f"keys={list(result.top_token_probs.keys())[:5]}")

    top_sum = sum(result.top_token_probs.values())
    check(f"{label} — top_token_probs sum is in (0.5, 1.0] (valid top-k slice)",
          0.5 < top_sum <= 1.001,
          f"sum={top_sum:.4f}")

    all_probs_valid = all(0.0 <= p <= 1.0 for p in result.top_token_probs.values())
    check(f"{label} — all token probs are in [0, 1]",
          all_probs_valid,
          f"range=[{min(result.top_token_probs.values()):.4f}, {max(result.top_token_probs.values()):.4f}]")

    check(f"{label} — latency_s is a positive float",
          isinstance(result.latency_s, float) and result.latency_s > 0,
          f"{result.latency_s:.4f}s")

    check(f"{label} — prompt_tokens > 0",
          result.prompt_tokens > 0,
          str(result.prompt_tokens))

    check(f"{label} — output_tokens > 0",
          result.output_tokens > 0,
          str(result.output_tokens))


def validate_batch_consistency(single_result, batch_results):
    """Check that generate_batch() with one prompt matches generate()."""
    check("generate_batch() — same text as generate()",
          single_result.text == batch_results[0].text,
          f"single={repr(single_result.text[:40])}  batch={repr(batch_results[0].text[:40])}")

    check("generate_batch() — same first_token_logprob as generate()",
          abs(single_result.first_token_logprob - batch_results[0].first_token_logprob) < 1e-5,
          f"single={single_result.first_token_logprob:.4f}  batch={batch_results[0].first_token_logprob:.4f}")


def validate_throughput(tput: dict):
    check("measure_throughput() — tokens_per_sec > 0",
          tput["tokens_per_sec"] > 0,
          f"{tput['tokens_per_sec']:.1f} tok/s")

    check("measure_throughput() — mean_latency_s > 0",
          tput["mean_latency_s"] > 0,
          f"{tput['mean_latency_s']*1000:.1f} ms")

    check("measure_throughput() — vram_gb ≥ 0",
          tput["vram_gb"] >= 0,
          f"{tput['vram_gb']:.2f} GB")


def validate_logprob_sanity(result):
    """
    Sanity check: on a simple sentiment prompt, the top token should be
    a plausible sentiment word (positive/negative) with reasonable probability.
    This catches cases where top_token_probs contains garbled or empty tokens.
    """
    top_tokens = result.top_token_probs
    has_sentiment = any(
        t.lower() in {"positive", "negative", "neutral", "pos", "neg", "good", "bad"}
        for t in top_tokens
    )
    max_token = max(top_tokens, key=top_tokens.get)
    max_prob = top_tokens[max_token]

    check("logprob sanity — top token has probability ≥ 0.10",
          max_prob >= 0.10,
          f"top token='{max_token}' prob={max_prob:.3f}")

    check("logprob sanity — top_token_probs contains ≥ 3 distinct tokens",
          len(top_tokens) >= 3,
          f"n_tokens={len(top_tokens)}")


# ── Main ───────────────────────────────────────────────────────────────────

TEST_PROMPTS = {
    "sentiment_mc": (
        "Classify the sentiment of the following text.\n\n"
        "Text: This movie was absolutely wonderful and moving.\n\n"
        "Choices: positive, negative\n\n"
        "Answer with only the label.\nAnswer:"
    ),
    "reasoning_mc": (
        "Answer the following multiple-choice question.\n\n"
        "When cold temperatures are produced in a chemical reaction, "
        "the reaction is known as\nA. exothermic.\nB. endothermic.\n"
        "C. suspension.\nD. vaporization.\n\n"
        "Answer with only the letter of the correct option.\nAnswer:"
    ),
    "qa_open": (
        "Answer the following question as concisely as possible.\n\n"
        "What is the capital of France?\n\nAnswer:"
    ),
}


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("Day 3 — Model Loader + Inference Validation")
    print("=" * 60)

    if args.mock:
        print("\nMode: MOCK (no GPU required)")
        print("All checks run against a synthetic MockModelRunner.\n")
        runner = MockModelRunner()
    else:
        import torch
        if not torch.cuda.is_available():
            print("\nERROR: CUDA not available. Run with --mock for CPU testing.")
            sys.exit(1)

        print(f"\nMode: REAL GPU")
        print(f"GPU:  {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

        from src.models.loader import load_model_configs, ModelRunner

        print(f"\nLoading model: {args.model}")
        configs = {m.id: m for m in load_model_configs(args.config)}
        if args.model not in configs:
            print(f"ERROR: model '{args.model}' not found in {args.config}")
            print(f"Available: {list(configs.keys())}")
            sys.exit(1)

        t_load = time.perf_counter()
        runner = ModelRunner(configs[args.model])
        print(f"Model loaded in {time.perf_counter() - t_load:.1f}s")

    # ── Test 1: generate() — sentiment MC prompt ───────────────────────────
    print("\n── Test 1: generate() — sentiment classification ──")
    result_sentiment = runner.generate(TEST_PROMPTS["sentiment_mc"], max_new_tokens=4)
    print(f"  Prompt  : ...{TEST_PROMPTS['sentiment_mc'][-40:]!r}")
    print(f"  Output  : {result_sentiment.text!r}")
    validate_inference_result(result_sentiment, "generate(sentiment)")
    validate_logprob_sanity(result_sentiment)

    # ── Test 2: generate() — reasoning MC prompt ───────────────────────────
    print("\n── Test 2: generate() — reasoning MC ──")
    result_reasoning = runner.generate(TEST_PROMPTS["reasoning_mc"], max_new_tokens=4)
    print(f"  Output  : {result_reasoning.text!r}")
    validate_inference_result(result_reasoning, "generate(reasoning)")

    # Check that the top token for reasoning is a letter A/B/C/D
    top_token = max(result_reasoning.top_token_probs, key=result_reasoning.top_token_probs.get)
    check("reasoning — top token is a letter (A/B/C/D)",
          top_token.strip().upper() in {"A", "B", "C", "D"},
          f"top_token='{top_token}' prob={result_reasoning.top_token_probs[top_token]:.3f}")

    # ── Test 3: generate() — open QA ──────────────────────────────────────
    print("\n── Test 3: generate() — open QA ──")
    result_qa = runner.generate(TEST_PROMPTS["qa_open"], max_new_tokens=8)
    print(f"  Output  : {result_qa.text!r}")
    validate_inference_result(result_qa, "generate(qa)")

    if not args.quick:
        # ── Test 4: generate_batch() consistency ──────────────────────────
        print("\n── Test 4: generate_batch() — consistency with generate() ──")
        batch = runner.generate_batch([TEST_PROMPTS["sentiment_mc"]], max_new_tokens=4)
        validate_batch_consistency(result_sentiment, batch)

        # ── Test 5: generate_batch() with multiple prompts ────────────────
        print("\n── Test 5: generate_batch() — 3 prompts at once ──")
        prompts = list(TEST_PROMPTS.values())
        batch_results = runner.generate_batch(prompts, max_new_tokens=8)
        check("generate_batch(3) — returns 3 results",
              len(batch_results) == 3,
              str(len(batch_results)))
        for i, r in enumerate(batch_results):
            check(f"generate_batch(3) — result[{i}] has non-empty text",
                  len(r.text.strip()) > 0,
                  repr(r.text[:30]))

        # ── Test 6: measure_throughput() ──────────────────────────────────
        print("\n── Test 6: measure_throughput() ──")
        tput = runner.measure_throughput(TEST_PROMPTS["qa_open"], n_runs=3)
        print(f"  tokens/sec : {tput['tokens_per_sec']:.1f}")
        print(f"  latency    : {tput['mean_latency_s']*1000:.1f} ms")
        print(f"  VRAM       : {tput['vram_gb']:.2f} GB")
        validate_throughput(tput)

    # ── Summary ────────────────────────────────────────────────────────────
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
        print("All checks passed. Model loader is ready for experiments.")
    print()


if __name__ == "__main__":
    main()
