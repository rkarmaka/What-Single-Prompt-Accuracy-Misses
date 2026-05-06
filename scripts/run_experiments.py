"""
Weeks 3–4 full experiment runner.

Runs 3 tasks × 6 models × 5 prompt variants and collects:
  - Accuracy per example
  - ECE_token (from log-probs)
  - ECE_verbal (from verbalized confidence)
  - ECE_gap
  - Spread + robustness stats
  - Throughput (tokens/sec) and peak VRAM

Resumable: if results/full/<model>/<task>/<dataset>/summary.json already
exists, that combination is skipped. Safe to re-run after interruption.

Output files per (model, task, dataset)
----------------------------------------
  summary.json      — metrics per prompt variant + robustness summary
  per_example.jsonl — one line per example with raw predictions and confidences

Usage
-----
    # Full suite (all instruct models, all tasks)
    python scripts/run_experiments.py

    # Single model or task (useful for debugging or partial reruns)
    python scripts/run_experiments.py --models phi-4-mini
    python scripts/run_experiments.py --tasks reasoning

    # Base vs. instruct ablation (Qwen 2.5 3B base + instruct)
    python scripts/run_experiments.py --ablation

    # Include GSM8K (secondary, contamination-flagged)
    python scripts/run_experiments.py --include-gsm8k

    # Run MMLU vs. MMLU-CF contamination audit (Qwen 2.5 7B only)
    python scripts/run_experiments.py --contamination-audit

Hardware
--------
    24GB VRAM — sufficient for 7B bfloat16 and smaller models.
    Models are loaded and unloaded sequentially to avoid OOM.
    GPU memory is explicitly freed between models via torch.cuda.empty_cache().
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from tqdm import tqdm

from src.data.loaders import DATASET_LOADERS, FEWSHOT_POOL_LOADERS, Example
from src.evaluation.calibration import (
    compute_ece_token,
    compute_ece_verbal,
    compute_ece_gap,
    count_labels_covered,
    extract_label_confidence,
    extract_pred_letter,
    get_verbal_suffix,
    parse_verbal_confidence,
    VERBAL_PROMPT_SUFFIX,
)
from src.evaluation.metrics import is_correct_mc, is_correct_qa
from src.evaluation.robustness import compute_robustness_stats
from src.evaluation.efficiency import compute_efficiency_stats, get_current_vram_gb
from src.models.loader import load_model_configs, ModelRunner
from src.prompts.loader import load_prompt_variants, render_prompt, get_fewshot_pool

RESULTS_DIR = ROOT / "results" / "full"

TASK_DATASETS = {
    "classification": ["sst2", "mnli", "ag_news"],
    "qa": ["squad2", "triviaqa"],
    "reasoning": ["arc_challenge", "mmlu_pro_reasoning", "livebench_reasoning"],
}

# GSM8K is secondary/flagged — only run if explicitly requested
SECONDARY_DATASETS = {
    "reasoning": ["gsm8k"],
}


def _delete_hf_cache(hf_path: str) -> None:
    """Delete the HuggingFace download cache for one model.

    Sequential multi-model runs accumulate ~8–15 GB per model in the HF cache.
    Deleting after each model's run keeps disk usage bounded to one model at a
    time.  The HF cache dir for 'org/model-name' is:
        $HF_HOME/hub/models--org--model-name/
    HF_HOME defaults to ~/.cache/huggingface.
    """
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    # HF encodes slashes as double-dashes in the cache dir name
    cache_name = "models--" + hf_path.replace("/", "--")
    cache_dir = hf_home / "hub" / cache_name
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print(f"  Deleted HF cache: {cache_dir}")
    else:
        print(f"  HF cache not found (already clean): {cache_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(TASK_DATASETS.keys()))
    p.add_argument("--models", nargs="+", default=None, help="Model IDs to run (default: all)")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Dataset IDs to run; if set, restricts to this subset "
                        "(default: all datasets under the selected --tasks).")
    p.add_argument("--n", type=int, default=500, help="Examples per dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--ablation", action="store_true", help="Run base vs. instruct ablation models")
    p.add_argument("--include-gsm8k", action="store_true", help="Include GSM8K (flagged as contaminated)")
    p.add_argument("--contamination-audit", action="store_true", help="Run MMLU vs. MMLU-CF audit only")
    p.add_argument("--keep-cache", action="store_true",
                   help="Do not delete HuggingFace model cache after each model run "
                        "(default: delete to reclaim disk space)")
    p.add_argument("--verbal-suffix", default="decimal_01",
                   choices=["decimal_01", "percent_0_100"],
                   help="Verbal confidence elicitation phrasing key "
                        "(see configs/verbal_suffixes.yaml). "
                        "'decimal_01' reproduces the paper's primary numbers; "
                        "'percent_0_100' is the reviewer-requested alt phrasing "
                        "for the D2/D3 phrasing-robustness rerun.")
    return p.parse_args()


def _is_correct(pred_text: str, example: Example) -> bool:
    """
    Task-aware correctness check — delegates to src.evaluation.metrics.

    MC tasks  → is_correct_mc: startswith letter match + CoT last-line check.
    QA tasks  → is_correct_qa: token-F1 >= 0.5 with alias support (TriviaQA).
    """
    if example.choices:
        return is_correct_mc(pred_text, example.label)
    else:
        aliases = example.metadata.get("aliases", []) if example.metadata else []
        return is_correct_qa(pred_text, example.label, aliases)


def evaluate_example(
    runner: ModelRunner,
    example: Example,
    prompt: str,
    variant_id: str,
    max_new_tokens: int = 32,
    verbal_suffix_key: str = "decimal_01",
) -> dict:
    """Run inference + ECE measurement for one example."""
    import math as _math

    result = runner.generate(prompt, max_new_tokens=max_new_tokens)
    pred_text = result.text.strip()

    correct = _is_correct(pred_text, example)

    # ECE_token confidence — must be P(predicted token), NOT P(gold token).
    # Calibration pairs confidence(prediction) with correct(prediction).
    # Using the gold token's probability would make a wrong-but-confident
    # prediction look like a low-confidence prediction, breaking calibration.
    #
    # For MC tasks we use a dedicated single-token generation call rather than
    # top_token_probs from the free-text result.  The free-text call sometimes
    # generates explanatory text first ("Based on..."), making first_meaningful_step
    # a non-label token and conf_token → 0 even when the answer is correct.
    # A max_tokens=1 call has only one generation step, so step 0 is always
    # P(next token | prompt) with no ambiguity.
    mc_conf_probs: dict[str, float] | None = None
    n_labels_covered = None
    n_labels_total = None
    if example.choices is not None:
        # Extract the letter the model actually predicted.  Our models emit
        # letter-first outputs ("A.\n\nExplanation: ...") for MC, so the
        # answer is at the TOP of pred_text, not the bottom.  A prior version
        # used pred_lines[-1] which took the explanation's first char and
        # silently corrupted conf_token on CoT outputs — see extract_pred_letter.
        valid_upper = {c.strip()[0].upper() for c in example.choices if c.strip()}
        pred_letter = extract_pred_letter(pred_text, valid_upper)
        mc_conf_probs = runner.generate_mc_confidence(prompt)
        conf_token = extract_label_confidence(
            mc_conf_probs, pred_letter, example.choices
        )
        n_labels_covered, n_labels_total = count_labels_covered(
            mc_conf_probs, example.choices
        )
    else:
        raw_lp = result.first_token_logprob
        conf_token = _math.exp(raw_lp) if raw_lp != float("-inf") else 0.0

    verbal_suffix = get_verbal_suffix(verbal_suffix_key)
    verbal_prompt = prompt + f"\n{result.text}" + verbal_suffix
    verbal_result = runner.generate(verbal_prompt, max_new_tokens=8)
    verbal_conf = parse_verbal_confidence(verbal_result.text)

    row = {
        "id": example.id,
        "dataset": example.dataset_id,
        "task": example.task_category,
        "label": example.label,
        "prediction": pred_text,
        "correct": correct,
        "conf_token": conf_token,
        "conf_verbal": verbal_conf,
        "latency_s": result.latency_s,
        "variant": variant_id,
        "verbal_suffix": verbal_suffix_key,
    }
    # Persist D1-relevant MC diagnostics so label-set-normalisation / top-k
    # truncation analysis can be re-run offline from per_example.jsonl without
    # re-running inference.  Only present for MC tasks (choices is not None).
    if mc_conf_probs is not None:
        # Keep only label-letter probabilities to bound storage: full top-200
        # dicts would balloon file size 10×.  Label-set-normalisation analysis
        # only needs the mass on valid choice letters.
        valid_letters = set()
        for c in example.choices or []:
            c = c.strip()
            if c:
                valid_letters.add(c[0].upper())
                valid_letters.add(c[0].lower())
        label_token_probs = {
            t: p for t, p in mc_conf_probs.items() if t.strip() in valid_letters
        }
        row["label_token_probs"] = label_token_probs
        row["n_labels_covered"] = n_labels_covered
        row["n_labels_total"] = n_labels_total
    return row


def run_task(
    runner: ModelRunner,
    model_id: str,
    task: str,
    dataset_id: str,
    examples: list[Example],
    out_dir: Path,
    n: int = 500,
    seed: int = 42,
    fewshot_pool: list[Example] | None = None,
    verbal_suffix_key: str = "decimal_01",
) -> dict:
    variants = load_prompt_variants(task)
    variant_accuracies = {}
    all_variant_results = {}

    for variant in variants:
        vid = variant["id"]

        # LiveBench is contamination-resistant by design; running all 5 prompt
        # variants would defeat the purpose. Only surface_paraphrase is used.
        if dataset_id == "livebench_reasoning" and vid != "surface_paraphrase":
            continue

        print(f"    [{dataset_id}] variant: {vid}")

        # Fewshot variants require a train-split pool. If none was loaded,
        # skip rather than silently sampling from the evaluation set — the
        # latter would reintroduce the exact test leakage we are trying to
        # prevent and would invalidate the robustness claim.
        if "fewshot" in vid and not fewshot_pool:
            print(
                f"    [{dataset_id}] SKIP {vid} — no train-split fewshot pool "
                f"available; running on eval split would leak test examples."
            )
            continue

        max_tok = variant.get("max_new_tokens", 32)
        per_example = []
        for ex in tqdm(examples, desc=f"      {vid}", leave=False):
            if "fewshot" in vid:
                fewshot = get_fewshot_pool(fewshot_pool, ex.id)
            else:
                fewshot = []
            prompt = render_prompt(variant, ex, fewshot)
            row = evaluate_example(
                runner, ex, prompt, vid,
                max_new_tokens=max_tok,
                verbal_suffix_key=verbal_suffix_key,
            )
            per_example.append(row)

        correctness = [r["correct"] for r in per_example]
        ece_token_confs = [r["conf_token"] for r in per_example]
        verbal_confs = [r["conf_verbal"] for r in per_example]

        accuracy = sum(correctness) / len(correctness)
        ece_tok = compute_ece_token(ece_token_confs, correctness)
        ece_verb = compute_ece_verbal(verbal_confs, correctness)
        gap = compute_ece_gap(ece_tok["ece"], ece_verb["ece"])

        variant_accuracies[vid] = accuracy
        all_variant_results[vid] = {
            "accuracy": accuracy,
            "ece_token": ece_tok["ece"],
            "ece_verbal": ece_verb["ece"],
            "ece_gap": gap,
            "verbal_parse_rate": ece_verb.get("parse_rate", float("nan")),
            "n_examples": len(examples),
            "failure_mode": variant["failure_mode"],
            "per_example": per_example,
        }

    # Exclude format_change from robustness spread per analysis_plan.md:
    # format_change induces CoT on reasoning tasks, causing near-zero accuracy
    # that conflates prompt-induced failure with genuine robustness brittleness.
    robustness_accs = {v: a for v, a in variant_accuracies.items() if v != "format_change"}
    robustness = compute_robustness_stats(robustness_accs)
    summary = {
        "model": model_id,
        "task": task,
        "dataset": dataset_id,
        "per_variant": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_example"}
            for k, v in all_variant_results.items()
        },
        "robustness": robustness,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save summary (no per-example data for size)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    # Save per-example data separately
    with open(out_dir / "per_example.jsonl", "w") as f:
        for vid, vdata in all_variant_results.items():
            for row in vdata.get("per_example", []):
                f.write(json.dumps(row) + "\n")

    return summary


def _load_mmlu_standard(subjects: list[str], n_per_subject: int, seed: int) -> list[dict]:
    """
    Load standard MMLU examples from cais/mmlu.

    Uses the same subjects as MMLU-Pro reasoning (math, physics, chemistry)
    so the contamination comparison is apples-to-apples.
    """
    import random as _random
    from datasets import load_dataset as _hf_load

    rng = _random.Random(seed)
    examples = []
    # cais/mmlu uses underscore-separated subject names
    hf_subject_map = {
        "math": "high_school_mathematics",
        "physics": "high_school_physics",
        "chemistry": "high_school_chemistry",
    }
    for subj_key in subjects:
        hf_name = hf_subject_map.get(subj_key, subj_key)
        try:
            ds = _hf_load("cais/mmlu", hf_name, split="test")
            rows = list(ds)
            if len(rows) > n_per_subject:
                rows = rng.sample(rows, n_per_subject)
            for i, row in enumerate(rows):
                choices = row["choices"]
                answer_idx = row["answer"]  # integer 0–3
                choice_labels = ["A", "B", "C", "D"]
                formatted = "\n".join(
                    f"{lbl}. {txt}" for lbl, txt in zip(choice_labels, choices)
                )
                examples.append({
                    "id": f"mmlu_{hf_name}_{i}",
                    "question": f"{row['question']}\n{formatted}",
                    "label": choice_labels[answer_idx],
                    "source": "mmlu_standard",
                    "subject": hf_name,
                })
        except Exception as e:
            print(f"  Warning: could not load MMLU subject '{hf_name}': {e}")
    return examples


def _load_mmlu_cf(subjects: list[str], n_per_subject: int, seed: int) -> list[dict]:
    """
    Load MMLU-CF (counterfactual) examples from TIGER-Lab/MMLU-CF.

    MMLU-CF replaces distractor options with plausible counterfactuals, making
    correct-answer retrieval from training data insufficient. An accuracy drop
    of 14–16 pp on Qwen/Llama is expected per the ACL 2025 paper.

    Dataset schema (expected):
        question  : str
        choices   : list[str]  (length 4)
        answer    : int        (0–3)
        subject   : str
    """
    import random as _random
    from datasets import load_dataset as _hf_load

    rng = _random.Random(seed)
    examples = []
    try:
        # MMLU-CF is a single dataset — filter by subject if the field exists
        ds = _hf_load("TIGER-Lab/MMLU-CF", split="test")
        all_rows = list(ds)

        # Subject filter (best-effort — schema may use 'subject' or 'category')
        target_keywords = {s.replace("_", " ") for s in subjects}
        def _subject_matches(row: dict) -> bool:
            subj = (row.get("subject") or row.get("category") or "").lower()
            return any(kw in subj for kw in target_keywords)

        filtered = [r for r in all_rows if _subject_matches(r)]
        if not filtered:
            # No subject field or no matches — use all available rows
            print(
                "  Warning: MMLU-CF subject filter returned 0 rows; "
                "using all available examples."
            )
            filtered = all_rows

        target_n = n_per_subject * len(subjects)
        if len(filtered) > target_n:
            filtered = rng.sample(filtered, target_n)

        for i, row in enumerate(filtered):
            choices = row["choices"]
            answer_idx = row["answer"]
            # answer may be int or letter string
            if isinstance(answer_idx, str):
                label = answer_idx.strip().upper()
            else:
                choice_labels = ["A", "B", "C", "D"]
                label = choice_labels[int(answer_idx)]
            choice_labels = ["A", "B", "C", "D"][: len(choices)]
            formatted = "\n".join(
                f"{lbl}. {txt}" for lbl, txt in zip(choice_labels, choices)
            )
            examples.append({
                "id": f"mmlu_cf_{i}",
                "question": f"{row['question']}\n{formatted}",
                "label": label,
                "source": "mmlu_cf",
                "subject": row.get("subject") or row.get("category") or "unknown",
            })
    except Exception as e:
        print(f"  Warning: could not load MMLU-CF (TIGER-Lab/MMLU-CF): {e}")
    return examples


def _run_mc_inference(runner: ModelRunner, examples: list[dict]) -> list[dict]:
    """Run MC inference on a list of {question, label} dicts; return results."""
    sampling_prompt = (
        "Answer the following question. Reply with only the letter of the "
        "correct answer (A, B, C, or D).\n\n"
        "Question: {question}\n\nAnswer:"
    )
    results = []
    for ex in tqdm(examples, desc="      inference", leave=False):
        prompt = sampling_prompt.format(question=ex["question"])
        result = runner.generate(prompt, max_new_tokens=4)
        pred = result.text.strip()
        pred_lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
        pred_letter = (pred_lines[-1][0].upper() if pred_lines and pred_lines[-1] else "")
        correct = pred_letter == ex["label"].upper()
        results.append({**ex, "prediction": pred, "pred_letter": pred_letter, "correct": correct})
    return results


def run_contamination_audit(runner: ModelRunner, model_id: str, out_dir: Path):
    """
    Run MMLU vs. MMLU-CF contamination audit for one model.

    Loads matching subsets of standard MMLU (cais/mmlu) and MMLU-CF
    (TIGER-Lab/MMLU-CF), runs the same inference pipeline on both, and
    reports the accuracy drop.

    A large drop (expected 14–16 pp for contaminated models per the ACL 2025
    paper) indicates the model memorized training-set answers rather than
    reasoning from the question. This is reported as a methodology note in
    the paper, not a primary result.
    """
    print("\nRunning contamination audit: MMLU vs. MMLU-CF")
    out_dir.mkdir(parents=True, exist_ok=True)

    SUBJECTS = ["math", "physics", "chemistry"]
    N_PER_SUBJECT = 50
    SEED = 42

    print("  Loading MMLU standard...")
    std_examples = _load_mmlu_standard(SUBJECTS, N_PER_SUBJECT, SEED)
    print(f"  Loaded {len(std_examples)} standard examples")

    print("  Loading MMLU-CF...")
    cf_examples = _load_mmlu_cf(SUBJECTS, N_PER_SUBJECT, SEED)
    print(f"  Loaded {len(cf_examples)} counterfactual examples")

    if not std_examples and not cf_examples:
        print("  Both datasets failed to load — skipping audit.")
        with open(out_dir / "contamination_audit.json", "w") as f:
            json.dump({"model": model_id, "status": "skipped — datasets unavailable"}, f)
        return

    audit_result: dict = {"model": model_id, "subjects": SUBJECTS}

    if std_examples:
        print(f"  Running inference on {len(std_examples)} MMLU standard examples...")
        std_results = _run_mc_inference(runner, std_examples)
        std_acc = sum(r["correct"] for r in std_results) / len(std_results)
        audit_result["mmlu_standard"] = {
            "n": len(std_results),
            "accuracy": round(std_acc, 4),
        }
        print(f"  MMLU standard accuracy: {std_acc:.3f}")
    else:
        audit_result["mmlu_standard"] = {"status": "load failed"}
        std_acc = None

    if cf_examples:
        print(f"  Running inference on {len(cf_examples)} MMLU-CF examples...")
        cf_results = _run_mc_inference(runner, cf_examples)
        cf_acc = sum(r["correct"] for r in cf_results) / len(cf_results)
        audit_result["mmlu_cf"] = {
            "n": len(cf_results),
            "accuracy": round(cf_acc, 4),
        }
        print(f"  MMLU-CF accuracy:       {cf_acc:.3f}")
    else:
        audit_result["mmlu_cf"] = {"status": "load failed"}
        cf_acc = None

    if std_acc is not None and cf_acc is not None:
        drop = std_acc - cf_acc
        audit_result["accuracy_drop"] = round(drop, 4)
        audit_result["contamination_signal"] = (
            "strong" if drop >= 0.14
            else "moderate" if drop >= 0.07
            else "weak"
        )
        print(f"  Accuracy drop:          {drop:+.3f}  ({audit_result['contamination_signal']} contamination signal)")
        print(f"  (Expected ~0.14–0.16 for Qwen/Llama per ACL 2025 MMLU-CF paper)")

    with open(out_dir / "contamination_audit.json", "w") as f:
        json.dump(audit_result, f, indent=2)


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_model_configs = load_model_configs(args.config, ablation=args.ablation)
    if args.models:
        all_model_configs = [m for m in all_model_configs if m.id in args.models]

    if not all_model_configs:
        print("No models matched. Check --models or configs/models.yaml.")
        return

    # Pre-load datasets
    print("Loading datasets...")
    loaded: dict[str, list[Example]] = {}
    fewshot_pools: dict[str, list[Example]] = {}
    for task in args.tasks:
        for did in TASK_DATASETS.get(task, []):
            if args.datasets and did not in args.datasets:
                continue
            if did not in loaded and did in DATASET_LOADERS:
                print(f"  {did}")
                try:
                    loaded[did] = DATASET_LOADERS[did](n=args.n, seed=args.seed)
                except Exception as e:
                    print(f"  Warning: failed to load {did}: {e}")
            if did not in fewshot_pools and did in FEWSHOT_POOL_LOADERS:
                try:
                    fewshot_pools[did] = FEWSHOT_POOL_LOADERS[did](n=100, seed=args.seed)
                except Exception as e:
                    print(f"  Warning: failed to load fewshot pool for {did}: {e}")

        if args.include_gsm8k:
            for did in SECONDARY_DATASETS.get(task, []):
                if did not in loaded and did in DATASET_LOADERS:
                    print(f"  {did} [SECONDARY — contamination flagged]")
                    loaded[did] = DATASET_LOADERS[did](n=200, seed=args.seed)

    for cfg in all_model_configs:
        print(f"\n{'='*60}")
        print(f"Model: {cfg.name}  ({cfg.size_b}B, {cfg.variant})")
        print(f"{'='*60}")

        runner = ModelRunner(cfg)

        # Efficiency measurement
        print("  Measuring throughput...")
        tput = runner.measure_throughput("What is the capital of France?", n_runs=10)
        efficiency_path = RESULTS_DIR / cfg.id / "efficiency.json"
        efficiency_path.parent.mkdir(parents=True, exist_ok=True)
        with open(efficiency_path, "w") as f:
            json.dump({**tput, "model": cfg.id, "size_b": cfg.size_b}, f, indent=2)
        print(f"  {tput['tokens_per_sec']:.1f} tok/s | {tput['vram_gb']:.2f} GB VRAM")

        if args.contamination_audit and cfg.id == "qwen-2.5-7b":
            run_contamination_audit(runner, cfg.id, RESULTS_DIR / cfg.id / "contamination_audit")

        for task in args.tasks:
            for did in TASK_DATASETS.get(task, []):
                if did not in loaded:
                    print(f"  Skipping {did} (not loaded)")
                    continue
                if args.datasets and did not in args.datasets:
                    continue

                # Alt-phrasing reruns write to a distinct subdir so they never
                # clobber the paper's primary numbers under decimal_01.
                if args.verbal_suffix == "decimal_01":
                    out_dir = RESULTS_DIR / cfg.id / task / did
                else:
                    out_dir = RESULTS_DIR / cfg.id / task / did / f"verbal_{args.verbal_suffix}"
                if (out_dir / "summary.json").exists():
                    print(f"  Skipping {did} (already done)")
                    continue

                print(f"\n  Task: {task} / {did}  ({len(loaded[did])} examples)")
                summary = run_task(
                    runner, cfg.id, task, did, loaded[did], out_dir,
                    fewshot_pool=fewshot_pools.get(did),
                    verbal_suffix_key=args.verbal_suffix,
                )

                # Print quick summary
                for vid, m in summary["per_variant"].items():
                    print(
                        f"    {vid:25s} acc={m['accuracy']:.3f} "
                        f"ece_tok={m['ece_token']:.3f} "
                        f"ece_verb={m['ece_verbal']:.3f} "
                        f"gap={m['ece_gap']:+.3f}"
                    )

        runner.teardown()
        del runner

        if not args.keep_cache:
            _delete_hf_cache(cfg.hf_path)

    print("\nAll experiments complete. Results in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
