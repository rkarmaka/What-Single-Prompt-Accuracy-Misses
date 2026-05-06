"""
Week 2 pilot run — methodology validation before full experiments.

Runs 2 task categories × 3 models × 5 prompt variants and validates:
  1. ECE_token pipeline — log-probs are returned and label confidence is extractable
  2. ECE_verbal pipeline — verbal confidence elicitation produces parseable values
  3. ECE_gap exists and is task-dependent (the flagship finding)
  4. Robustness Spread is non-zero (prompt variants produce different results)
  5. Results save correctly to results/pilot/

Run this before committing to the full experiment suite. If ECE_gap is flat
or near-zero across both tasks and all 3 models, trigger Plan B (robustness
non-monotonicity becomes the lead finding — see research_plan.md).

Usage
-----
    # Quick smoke test — mock runner (no GPU required)
    python scripts/run_pilot.py --mock --n 20

    # Standard pilot on GPU (200 examples per dataset)
    python scripts/run_pilot.py

    # Custom tasks or models on GPU
    python scripts/run_pilot.py --tasks classification --models phi-4-mini

    # Skip verbal confidence elicitation (faster, no ECE_verbal)
    python scripts/run_pilot.py --quick

Output
------
Per (model, task, dataset):
    results/pilot/<model_id>/<task>/<dataset>/summary.json
    results/pilot/<model_id>/<task>/<dataset>/per_example.jsonl

summary.json fields:
    model, task, dataset, per_variant (accuracy/ece_token/ece_verbal/ece_gap
    /verbal_parse_rate/spread per variant), robustness (spread/mean/std).

per_example.jsonl fields (one JSON line per example × prompt variant):
    example_id, prompt_variant, label, prediction, correct, conf_token,
    verbal_conf, first_token_logprob, token_logprobs (first 5), latency_s,
    prompt_tokens, output_tokens.

Resumability
------------
If summary.json already exists for a (model, task, dataset) combination, that
run is skipped automatically. Use --force to overwrite.

Decision point (Day 14)
------------------------
After the pilot, write results/pilot/pilot_summary.md with:
  - ECE_gap by task (classification vs. reasoning)
  - Verbal parse rates per model
  - Plan A vs. Plan B decision
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Load .env (HF_TOKEN, etc.) if present. python-dotenv is optional — the package
# is not in the core requirements for environments that inject secrets via the
# shell environment directly (e.g. AWS, CI).
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from tqdm import tqdm

from src.data.loaders import DATASET_LOADERS, FEWSHOT_POOL_LOADERS, Example
from src.evaluation.calibration import (
    VERBAL_PROMPT_SUFFIX,
    compute_ece_gap,
    compute_ece_token,
    compute_ece_verbal,
    elicit_verbal_confidence,
    extract_label_confidence,
)
from src.evaluation.metrics import is_correct_mc, is_correct_qa
from src.evaluation.robustness import compute_robustness_stats
from src.prompts.loader import get_fewshot_pool, load_prompt_variants, render_prompt

PILOT_MODELS = ["llama-3.2-3b-instruct", "qwen-2.5-7b-instruct", "qwen-2.5-3b-instruct", "gemma-3-4b-instruct", "llama-3.2-3b-base", "qwen-2.5-7b-base", "gemma-3-4b-base", "qwen-2.5-3b-base"]
PILOT_TASKS = ["classification", "reasoning"]
PILOT_DATASETS = {
    "classification": ["sst2"],
    "reasoning": ["arc_challenge"],
}
RESULTS_DIR = ROOT / "results" / "pilot"


# ── Mock runner (CPU / no vLLM) ────────────────────────────────────────────

class _MockResult:
    """Minimal InferenceResult for mock mode."""
    def __init__(self, text: str, prompt_tokens: int):
        self.text = text
        self.token_logprobs = [-0.35, -0.82, -1.10]
        self.first_token_logprob = -0.35
        self.latency_s = 0.002
        self.prompt_tokens = prompt_tokens
        self.output_tokens = 1
        # Return appropriate top_token_probs based on what the task looks like
        if "Answer with only the letter" in text or VERBAL_PROMPT_SUFFIX in text:
            self.top_token_probs = {"B": 0.62, "A": 0.20, "C": 0.10, "D": 0.08}
        else:
            self.top_token_probs = {"positive": 0.71, "negative": 0.18, "neutral": 0.11}


class _MockModelRunner:
    """
    Stand-in for ModelRunner that returns synthetic but structurally valid
    outputs. Used for CPU/dev-machine integration testing.

    Verbal confidence prompts (those containing VERBAL_PROMPT_SUFFIX or
    VERBAL_PROMPT_SUFFIX_FALLBACK) always return "0.75" so parse_rate=1.0.
    MC prompts return "B". Sentiment prompts return " positive".
    """
    def __init__(self, config=None):
        self.config = config

    def _response_for(self, prompt: str) -> str:
        if VERBAL_PROMPT_SUFFIX.strip()[:20] in prompt or "Confidence (0.0" in prompt:
            return "0.75"
        if "Answer with only the letter" in prompt or "\nA." in prompt or "A. " in prompt:
            return " B"
        return " positive"

    def generate(self, prompt: str, max_new_tokens: int = 64,
                 temperature: float = 0.0, **kwargs) -> _MockResult:
        time.sleep(0.001)
        text = self._response_for(prompt)
        return _MockResult(text, prompt_tokens=len(prompt.split()))

    def generate_batch(self, prompts: list[str], **kwargs) -> list[_MockResult]:
        return [self.generate(p, **kwargs) for p in prompts]

    def generate_mc_confidence(self, prompt: str, **kwargs) -> dict[str, float]:
        """Return synthetic MC confidence distribution for mock mode."""
        return {"B": 0.62, "A": 0.20, "C": 0.10, "D": 0.08}

    def measure_throughput(self, prompt: str, n_runs: int = 5) -> dict:
        return {
            "tokens_per_sec": 120.0,
            "mean_latency_s": 0.002,
            "mean_output_tokens": 1.0,
            "n_runs": n_runs,
            "vram_gb": 0.0,
        }


# ── Correctness check ──────────────────────────────────────────────────────

def is_correct(prediction: str, example: Example) -> bool:
    """
    Task-aware correctness — delegates to src.evaluation.metrics.

    MC (classification/reasoning): letter startswith + CoT last-line check.
    QA: token-F1 >= 0.5 with alias support.
    """
    if example.choices:
        return is_correct_mc(prediction, example.label)
    else:
        aliases = example.metadata.get("aliases", []) if example.metadata else []
        return is_correct_qa(prediction, example.label, aliases)


# ── Core runner ────────────────────────────────────────────────────────────

def run_model_on_dataset(
    runner,
    examples: list[Example],
    task: str,
    dataset_id: str,
    model_id: str,
    variants: list[dict],
    fewshot_pool: list[Example],
    out_dir: Path,
    quick: bool = False,
) -> dict:
    """
    Run one model over one dataset across all 5 prompt variants.

    Saves:
        out_dir/summary.json      — per-variant metrics + robustness stats
        out_dir/per_example.jsonl — one line per (example × variant)

    Returns the summary dict.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_example.jsonl"

    variant_accuracies: dict[str, float] = {}
    per_variant_metrics: dict[str, dict] = {}

    with open(jsonl_path, "w") as jsonl_f:
        for variant in variants:
            vid = variant["id"]

            # Skip fewshot variants when no train-split pool is available.
            # Sampling from the eval set would leak test examples into the
            # prompt and invalidate the robustness measurement.
            if "fewshot" in vid and not fewshot_pool:
                print(
                    f"    SKIP {vid} — no train-split fewshot pool for "
                    f"{dataset_id}; would leak eval examples."
                )
                continue

            print(f"    Variant: {vid}")

            predictions, correctness, token_confs, verbal_confs = [], [], [], []
            per_example_rows = []

            for ex in tqdm(examples, desc=f"      {vid}", leave=False):
                # ── Build prompt ────────────────────────────────────────────
                fewshot = get_fewshot_pool(fewshot_pool, ex.id) \
                          if "fewshot" in vid else []
                prompt = render_prompt(variant, ex, fewshot)

                # ── Task inference ──────────────────────────────────────────
                result = runner.generate(prompt, max_new_tokens=variant.get("max_new_tokens", 16))
                pred_text = result.text.strip()

                correct = is_correct(pred_text, ex)
                predictions.append(pred_text)
                correctness.append(correct)

                # ── ECE_token confidence ────────────────────────────────────
                # P(predicted token), not P(gold token).
                # Calibration pairs confidence(prediction) with correct(prediction).
                #
                # For MC tasks: use a dedicated single-token call instead of
                # top_token_probs from the free-text result.  Free generation
                # sometimes starts with explanatory text ("Based on..."), making
                # first_meaningful_step a non-label token and conf_token → 0 even
                # when the model is correct (bimodal artifact).  max_tokens=1 has
                # only one step, so step 0 is always P(next token | prompt).
                if ex.choices is not None:
                    pred_lines = [ln.strip() for ln in pred_text.splitlines() if ln.strip()]
                    pred_answer = pred_lines[-1] if pred_lines else pred_text
                    pred_letter = pred_answer[0].upper() if pred_answer else ""
                    mc_conf_probs = runner.generate_mc_confidence(prompt)
                    conf_token = extract_label_confidence(
                        mc_conf_probs, pred_letter, ex.choices
                    )
                else:
                    import math as _math
                    raw_lp = result.first_token_logprob
                    conf_token = _math.exp(raw_lp) if raw_lp != float("-inf") else 0.0
                token_confs.append(conf_token)

                # ── ECE_verbal confidence ───────────────────────────────────
                verbal_conf = None
                if not quick:
                    verbal_conf = elicit_verbal_confidence(
                        runner, prompt, pred_text
                    )
                verbal_confs.append(verbal_conf)

                # ── Per-example record ──────────────────────────────────────
                row = {
                    "example_id": ex.id,
                    "prompt_variant": vid,
                    "label": ex.label,
                    "prediction": pred_text,
                    "correct": correct,
                    "conf_token": conf_token,
                    "verbal_conf": verbal_conf,
                    "first_token_logprob": result.first_token_logprob,
                    "token_logprobs": result.token_logprobs[:5],  # save first 5
                    "latency_s": result.latency_s,
                    "prompt_tokens": result.prompt_tokens,
                    "output_tokens": result.output_tokens,
                }
                per_example_rows.append(row)
                jsonl_f.write(json.dumps(row) + "\n")

            # ── Per-variant metrics ─────────────────────────────────────────
            accuracy = sum(correctness) / len(correctness)
            ece_tok = compute_ece_token(token_confs, correctness)
            ece_verb = compute_ece_verbal(verbal_confs, correctness)
            gap = compute_ece_gap(ece_tok["ece"], ece_verb["ece"])

            variant_accuracies[vid] = accuracy
            per_variant_metrics[vid] = {
                "accuracy": round(accuracy, 4),
                "ece_token": round(ece_tok["ece"], 4),
                "ece_verbal": round(ece_verb["ece"], 4) if not quick else None,
                "ece_gap": round(gap, 4) if not quick else None,
                "verbal_parse_rate": round(ece_verb.get("parse_rate", 0.0), 4),
                "n_examples": len(examples),
                "failure_mode": variant["failure_mode"],
            }

    # ── Robustness across variants ──────────────────────────────────────────
    # Exclude format_change per analysis_plan.md: it causes CoT-catastrophe
    # on reasoning tasks, inflating spread with prompt-induced failure rather
    # than genuine robustness brittleness.
    robustness_accs = {v: a for v, a in variant_accuracies.items() if v != "format_change"}
    robustness = compute_robustness_stats(robustness_accs)

    summary = {
        "model": model_id,
        "task": task,
        "dataset": dataset_id,
        "per_variant": per_variant_metrics,
        "robustness": robustness,
    }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"    Saved summary  → {summary_path}")
    print(f"    Saved examples → {jsonl_path}")
    return summary


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true",
                   help="Use mock runner (no GPU / vLLM required)")
    p.add_argument("--tasks", nargs="+", default=PILOT_TASKS)
    p.add_argument("--models", nargs="+", default=PILOT_MODELS)
    p.add_argument("--n", type=int, default=200, help="Examples per dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--quick", action="store_true",
                   help="Skip verbal confidence elicitation")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing results (default: skip completed runs)")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Validate mode ───────────────────────────────────────────────────────
    if not args.mock:
        try:
            import torch
            if not torch.cuda.is_available():
                print("ERROR: CUDA not available. Run with --mock for CPU testing.")
                sys.exit(1)
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        except ImportError:
            print("ERROR: torch not installed. Run with --mock for CPU testing.")
            sys.exit(1)

    # ── Load datasets ───────────────────────────────────────────────────────
    print("\nLoading datasets...")
    all_datasets: dict[str, list[Example]] = {}
    fewshot_pools: dict[str, list[Example]] = {}
    for task in args.tasks:
        for did in PILOT_DATASETS.get(task, []):
            if did in DATASET_LOADERS:
                print(f"  {did} → {args.n} examples")
                all_datasets[did] = DATASET_LOADERS[did](n=args.n, seed=args.seed)
            if did in FEWSHOT_POOL_LOADERS:
                try:
                    fewshot_pools[did] = FEWSHOT_POOL_LOADERS[did](n=100, seed=args.seed)
                except Exception as e:
                    print(f"  Warning: failed to load fewshot pool for {did}: {e}")

    # ── Load model configs (real mode only) ────────────────────────────────
    model_configs = {}
    if not args.mock:
        from src.models.loader import load_model_configs, ModelRunner
        model_configs = {
            m.id: m for m in load_model_configs(args.config)
            if m.id in args.models
        }

    # ── Main loop ──────────────────────────────────────────────────────────
    for model_id in args.models:
        print(f"\n{'='*60}")

        if args.mock:
            print(f"Model: {model_id}  [MOCK]")
            runner = _MockModelRunner()
        else:
            if model_id not in model_configs:
                print(f"Model '{model_id}' not found in config, skipping.")
                continue
            cfg = model_configs[model_id]
            print(f"Model: {cfg.name}  ({cfg.size_b}B)")
            runner = ModelRunner(cfg)

        print(f"{'='*60}")

        # Throughput baseline
        print("  Throughput baseline...")
        tput = runner.measure_throughput("What is the capital of France?", n_runs=3)
        print(f"  {tput['tokens_per_sec']:.1f} tok/s  |  VRAM: {tput['vram_gb']:.2f} GB")

        for task in args.tasks:
            variants = load_prompt_variants(task)

            for did in PILOT_DATASETS.get(task, []):
                if did not in all_datasets:
                    continue
                examples = all_datasets[did]

                out_dir = RESULTS_DIR / model_id / task / did

                # Resumability check
                if not args.force and (out_dir / "summary.json").exists():
                    print(f"\n  [skip] {model_id}/{task}/{did} — summary.json exists")
                    continue

                print(f"\n  Task: {task} / Dataset: {did}  ({len(examples)} examples)")

                summary = run_model_on_dataset(
                    runner=runner,
                    examples=examples,
                    task=task,
                    dataset_id=did,
                    model_id=model_id,
                    variants=variants,
                    fewshot_pool=fewshot_pools.get(did),
                    out_dir=out_dir,
                    quick=args.quick,
                )

                # Console summary
                print(f"\n  Results for {model_id} / {did}:")
                header = f"  {'variant':25s} {'acc':>6} {'ece_tok':>8} " \
                         f"{'ece_verb':>9} {'gap':>7} {'parse':>6}"
                print(header)
                print("  " + "-" * (len(header) - 2))
                for vid, m in summary["per_variant"].items():
                    ev = m["ece_verbal"] if m["ece_verbal"] is not None else float("nan")
                    gp = m["ece_gap"]    if m["ece_gap"]    is not None else float("nan")
                    print(
                        f"  {vid:25s} {m['accuracy']:6.3f} "
                        f"{m['ece_token']:8.3f} {ev:9.3f} "
                        f"{gp:+7.3f} {m['verbal_parse_rate']:6.2f}"
                    )
                rob = summary["robustness"]
                print(f"\n  Spread: {rob['spread']:.3f}  "
                      f"Mean: {rob['mean']:.3f}  Std: {rob['std']:.3f}  "
                      f"Best: {rob['best_variant']}  Worst: {rob['worst_variant']}")

        # Free GPU memory before next model
        if not args.mock:
            import gc
            del runner
            gc.collect()
            import torch
            torch.cuda.empty_cache()

    print(f"\nPilot complete. Results in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
