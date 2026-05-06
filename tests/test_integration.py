"""
Day 7 test script — end-to-end integration validation.

Runs the full pilot pipeline in mock mode on 20 SST-2 examples and validates
that every output file is structurally complete and internally consistent:

  Pipeline tests
  --------------
  1. run_pilot.py --mock executes without error
  2. summary.json exists and has the correct top-level keys
  3. summary.json has exactly 5 prompt variants
  4. Each variant entry has all required metric fields with valid values
  5. Robustness block is present and spread/mean/std are finite
  6. per_example.jsonl exists and has the correct number of lines
  7. Each JSONL line parses as valid JSON with all required fields
  8. JSONL field value types are correct (float confs, bool correct, etc.)
  9. Resumability: re-running skips the completed run (no overwrite)
  10. --force flag overwrites existing results

  Consistency checks
  ------------------
  11. n_examples in summary matches line count in JSONL (per variant)
  12. accuracy in summary matches recomputed accuracy from JSONL
  13. spread in robustness equals max(acc) - min(acc) across variants
  14. verbal_parse_rate matches fraction of non-null verbal_conf in JSONL

  Edge cases
  ----------
  15. --quick mode: ece_verbal and ece_gap are null in summary, verbal_conf
      is null in every JSONL row
  16. Reasoning task (ARC) produces letter predictions (B, not "positive")

Usage
-----
    python scripts/test_integration.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_BASE = ROOT / "results" / "pilot"
REQUIRED_SUMMARY_KEYS = {"model", "task", "dataset", "per_variant", "robustness"}
REQUIRED_VARIANT_KEYS = {
    "accuracy", "ece_token", "ece_verbal", "ece_gap",
    "verbal_parse_rate", "n_examples", "failure_mode",
}
REQUIRED_EXAMPLE_KEYS = {
    "example_id", "prompt_variant", "label", "prediction", "correct",
    "conf_token", "verbal_conf", "first_token_logprob", "token_logprobs",
    "latency_s", "prompt_tokens", "output_tokens",
}
REQUIRED_ROBUSTNESS_KEYS = {"spread", "mean", "std", "worst_variant", "best_variant"}
EXPECTED_VARIANTS = {
    "surface_paraphrase", "instruction_reorder", "fewshot_3",
    "format_change", "implicit_framing",
}


# ── Test helpers ───────────────────────────────────────────────────────────

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"

results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f"  →  {detail}" if detail else ""))
    results.append((name, condition, detail))


def run_pilot(*extra_args: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_pilot.py"),
        "--mock", "--n", "20",
        "--tasks", "classification",
        "--models", "llama-3.2-3b",
        *extra_args,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def load_summary(model_id: str, task: str, dataset_id: str) -> dict | None:
    path = RESULTS_BASE / model_id / task / dataset_id / "summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_jsonl(model_id: str, task: str, dataset_id: str) -> list[dict]:
    path = RESULTS_BASE / model_id / task / dataset_id / "per_example.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ── 1. Pipeline execution ──────────────────────────────────────────────────

def test_pipeline_runs():
    print("\n── 1. Pipeline execution ──")
    # Clean previous run first to test from scratch
    import shutil
    run_dir = RESULTS_BASE / "llama-3.2-3b" / "classification" / "sst2"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    proc = run_pilot()
    check("run_pilot.py --mock exits with code 0",
          proc.returncode == 0,
          f"returncode={proc.returncode}\nstderr={proc.stderr[-300:] if proc.stderr else ''}")
    check("stdout contains 'Pilot complete'",
          "Pilot complete" in proc.stdout, "")
    check("stdout contains throughput line",
          "tok/s" in proc.stdout, "")
    check("stdout contains variant names",
          "surface_paraphrase" in proc.stdout, "")


# ── 2–5. summary.json structure ───────────────────────────────────────────

def test_summary_structure():
    print("\n── 2–5. summary.json structure ──")

    summary = load_summary("llama-3.2-3b", "classification", "sst2")
    check("summary.json exists", summary is not None, "")
    if summary is None:
        return

    # Top-level keys
    missing = REQUIRED_SUMMARY_KEYS - set(summary.keys())
    check("summary has all required top-level keys",
          len(missing) == 0, f"missing={missing}")
    check("summary.model = 'llama-3.2-3b'",
          summary.get("model") == "llama-3.2-3b", str(summary.get("model")))
    check("summary.task = 'classification'",
          summary.get("task") == "classification", str(summary.get("task")))
    check("summary.dataset = 'sst2'",
          summary.get("dataset") == "sst2", str(summary.get("dataset")))

    # per_variant: exactly 5 entries
    pv = summary.get("per_variant", {})
    check("per_variant has exactly 5 entries",
          len(pv) == 5, str(len(pv)))
    check("per_variant has all 5 expected IDs",
          set(pv.keys()) == EXPECTED_VARIANTS,
          str(set(pv.keys()) - EXPECTED_VARIANTS))

    # Each variant entry
    for vid, metrics in pv.items():
        missing_keys = REQUIRED_VARIANT_KEYS - set(metrics.keys())
        check(f"variant '{vid}' has all required keys",
              len(missing_keys) == 0, f"missing={missing_keys}")
        check(f"variant '{vid}' accuracy in [0,1]",
              isinstance(metrics["accuracy"], float) and
              0.0 <= metrics["accuracy"] <= 1.0,
              str(metrics["accuracy"]))
        check(f"variant '{vid}' ece_token is finite",
              isinstance(metrics["ece_token"], float) and
              not math.isnan(metrics["ece_token"]) and
              0.0 <= metrics["ece_token"] <= 1.0,
              str(metrics["ece_token"]))
        check(f"variant '{vid}' verbal_parse_rate in [0,1]",
              isinstance(metrics["verbal_parse_rate"], float) and
              0.0 <= metrics["verbal_parse_rate"] <= 1.0,
              str(metrics["verbal_parse_rate"]))
        check(f"variant '{vid}' n_examples = 20",
              metrics["n_examples"] == 20, str(metrics["n_examples"]))
        check(f"variant '{vid}' failure_mode is a non-empty string",
              isinstance(metrics["failure_mode"], str) and
              len(metrics["failure_mode"]) > 0,
              repr(metrics["failure_mode"]))

    # Robustness block
    rob = summary.get("robustness", {})
    missing_rob = REQUIRED_ROBUSTNESS_KEYS - set(rob.keys())
    check("robustness block has all required keys",
          len(missing_rob) == 0, f"missing={missing_rob}")
    check("robustness.spread is a non-negative float",
          isinstance(rob.get("spread"), float) and rob["spread"] >= 0,
          str(rob.get("spread")))
    check("robustness.mean is a float in [0,1]",
          isinstance(rob.get("mean"), float) and 0.0 <= rob["mean"] <= 1.0,
          str(rob.get("mean")))
    check("robustness.std is a non-negative float",
          isinstance(rob.get("std"), float) and rob["std"] >= 0,
          str(rob.get("std")))
    check("robustness.best_variant is a known variant ID",
          rob.get("best_variant") in EXPECTED_VARIANTS,
          str(rob.get("best_variant")))
    check("robustness.worst_variant is a known variant ID",
          rob.get("worst_variant") in EXPECTED_VARIANTS,
          str(rob.get("worst_variant")))


# ── 6–8. per_example.jsonl structure ──────────────────────────────────────

def test_jsonl_structure():
    print("\n── 6–8. per_example.jsonl structure ──")

    rows = load_jsonl("llama-3.2-3b", "classification", "sst2")
    # 20 examples × 5 variants = 100 lines
    check("per_example.jsonl exists and has 100 lines (20 × 5 variants)",
          len(rows) == 100, str(len(rows)))

    if not rows:
        return

    for i, row in enumerate(rows[:5]):  # spot-check first 5
        missing = REQUIRED_EXAMPLE_KEYS - set(row.keys())
        check(f"row[{i}] has all required keys",
              len(missing) == 0, f"missing={missing}")

        check(f"row[{i}] example_id is a non-empty string",
              isinstance(row["example_id"], str) and len(row["example_id"]) > 0,
              str(row["example_id"]))
        check(f"row[{i}] prompt_variant is a known ID",
              row["prompt_variant"] in EXPECTED_VARIANTS,
              str(row["prompt_variant"]))
        check(f"row[{i}] correct is bool",
              isinstance(row["correct"], bool), str(type(row["correct"])))
        check(f"row[{i}] conf_token in [0,1]",
              isinstance(row["conf_token"], float) and 0.0 <= row["conf_token"] <= 1.0,
              str(row["conf_token"]))
        check(f"row[{i}] first_token_logprob <= 0",
              isinstance(row["first_token_logprob"], float) and
              row["first_token_logprob"] <= 0.0,
              str(row["first_token_logprob"]))
        check(f"row[{i}] token_logprobs is a non-empty list",
              isinstance(row["token_logprobs"], list) and len(row["token_logprobs"]) > 0,
              str(row["token_logprobs"]))
        check(f"row[{i}] latency_s > 0",
              isinstance(row["latency_s"], float) and row["latency_s"] > 0,
              str(row["latency_s"]))
        check(f"row[{i}] prompt_tokens > 0",
              isinstance(row["prompt_tokens"], int) and row["prompt_tokens"] > 0,
              str(row["prompt_tokens"]))

    # verbal_conf: should be float or null
    n_null_verbal = sum(1 for r in rows if r["verbal_conf"] is None)
    n_float_verbal = sum(1 for r in rows if isinstance(r["verbal_conf"], float))
    check("verbal_conf: all values are float or null",
          n_null_verbal + n_float_verbal == 100,
          f"null={n_null_verbal} float={n_float_verbal}")
    check("verbal_conf: at least some are parseable (mock returns 0.75)",
          n_float_verbal > 0, f"float={n_float_verbal}")


# ── 9–10. Resumability ─────────────────────────────────────────────────────

def test_resumability():
    print("\n── 9–10. Resumability ──")

    summary_path = RESULTS_BASE / "llama-3.2-3b" / "classification" / "sst2" / "summary.json"

    # Record mtime of existing summary
    mtime_before = summary_path.stat().st_mtime if summary_path.exists() else None

    # Re-run without --force → should skip
    proc = run_pilot()
    check("re-run without --force exits 0", proc.returncode == 0, "")
    check("re-run without --force prints '[skip]'",
          "[skip]" in proc.stdout, proc.stdout[:200])

    mtime_after = summary_path.stat().st_mtime if summary_path.exists() else None
    check("re-run without --force does NOT modify summary.json",
          mtime_before == mtime_after,
          f"before={mtime_before} after={mtime_after}")

    # Re-run with --force → should overwrite
    proc_force = run_pilot("--force")
    check("re-run with --force exits 0", proc_force.returncode == 0, "")
    check("re-run with --force does NOT print '[skip]'",
          "[skip]" not in proc_force.stdout, "")
    mtime_forced = summary_path.stat().st_mtime if summary_path.exists() else None
    check("re-run with --force updates summary.json mtime",
          mtime_forced != mtime_before,
          f"before={mtime_before} forced={mtime_forced}")


# ── 11–14. Consistency checks ─────────────────────────────────────────────

def test_consistency():
    print("\n── 11–14. Consistency checks ──")

    summary = load_summary("llama-3.2-3b", "classification", "sst2")
    rows = load_jsonl("llama-3.2-3b", "classification", "sst2")
    if not summary or not rows:
        check("consistency — data available", False, "missing files"); return

    pv = summary["per_variant"]

    # Group JSONL rows by variant
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_variant[row["prompt_variant"]].append(row)

    # 11. n_examples per variant
    for vid in EXPECTED_VARIANTS:
        n = len(by_variant.get(vid, []))
        check(f"n_examples: JSONL has 20 rows for variant '{vid}'",
              n == 20, str(n))

    # 12. Recompute accuracy from JSONL and compare to summary
    for vid, variant_rows in by_variant.items():
        recomputed_acc = sum(1 for r in variant_rows if r["correct"]) / len(variant_rows)
        stored_acc = pv.get(vid, {}).get("accuracy", -1)
        check(f"accuracy consistency: '{vid}' JSONL={recomputed_acc:.4f} == summary={stored_acc:.4f}",
              abs(recomputed_acc - stored_acc) < 1e-4,
              f"diff={abs(recomputed_acc - stored_acc):.6f}")

    # 13. Spread = max(acc) - min(acc) across variants
    accs = {vid: pv[vid]["accuracy"] for vid in pv}
    recomputed_spread = max(accs.values()) - min(accs.values())
    stored_spread = summary["robustness"]["spread"]
    check(f"spread consistency: recomputed={recomputed_spread:.4f} == stored={stored_spread:.4f}",
          abs(recomputed_spread - stored_spread) < 1e-4,
          f"diff={abs(recomputed_spread - stored_spread):.6f}")

    # 14. verbal_parse_rate = fraction of non-null verbal_conf in JSONL
    for vid, variant_rows in by_variant.items():
        n_parsed = sum(1 for r in variant_rows if r["verbal_conf"] is not None)
        recomputed_rate = n_parsed / len(variant_rows)
        stored_rate = pv.get(vid, {}).get("verbal_parse_rate", -1)
        check(f"parse_rate consistency: '{vid}' JSONL={recomputed_rate:.4f} == summary={stored_rate:.4f}",
              abs(recomputed_rate - stored_rate) < 1e-4,
              f"diff={abs(recomputed_rate - stored_rate):.6f}")


# ── 15. --quick mode ───────────────────────────────────────────────────────

def test_quick_mode():
    print("\n── 15. --quick mode ──")

    import shutil
    run_dir = RESULTS_BASE / "llama-3.2-3b" / "classification" / "sst2"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    proc = run_pilot("--quick")
    check("--quick exits 0", proc.returncode == 0, "")

    summary = load_summary("llama-3.2-3b", "classification", "sst2")
    rows = load_jsonl("llama-3.2-3b", "classification", "sst2")

    if summary:
        for vid, metrics in summary["per_variant"].items():
            check(f"--quick: ece_verbal is null for variant '{vid}'",
                  metrics.get("ece_verbal") is None,
                  str(metrics.get("ece_verbal")))
            check(f"--quick: ece_gap is null for variant '{vid}'",
                  metrics.get("ece_gap") is None,
                  str(metrics.get("ece_gap")))

    if rows:
        all_null = all(r["verbal_conf"] is None for r in rows)
        check("--quick: all verbal_conf values are null in JSONL",
              all_null, f"non-null count={sum(1 for r in rows if r['verbal_conf'] is not None)}")

    # Restore full run for subsequent tests
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_pilot()  # re-run full version


# ── 16. Reasoning task produces letter predictions ─────────────────────────

def test_reasoning_predictions():
    print("\n── 16. Reasoning task — letter predictions ──")

    import shutil
    run_dir = RESULTS_BASE / "llama-3.2-3b" / "reasoning" / "arc_challenge"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    # Run reasoning task in mock mode
    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_pilot.py"),
        "--mock", "--n", "20", "--quick",
        "--tasks", "reasoning",
        "--models", "llama-3.2-3b",
    ]
    import subprocess as sp
    proc = sp.run(cmd, capture_output=True, text=True)
    check("reasoning task run exits 0", proc.returncode == 0,
          f"stderr={proc.stderr[-200:]}")

    rows = load_jsonl("llama-3.2-3b", "reasoning", "arc_challenge")
    check("reasoning: per_example.jsonl has 100 lines",
          len(rows) == 100, str(len(rows)))

    if rows:
        # Mock returns "B" for MC prompts
        letter_preds = sum(1 for r in rows
                           if r["prediction"].strip().upper() in {"A","B","C","D"})
        check("reasoning: most predictions are single letters",
              letter_preds > 80, f"{letter_preds}/100 are letters")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("Day 7 — Integration Test")
    print("=" * 60)

    test_pipeline_runs()
    test_summary_structure()
    test_jsonl_structure()
    test_resumability()
    test_consistency()
    test_quick_mode()
    test_reasoning_predictions()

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
        print("All checks passed. Integration pipeline is ready for Week 2.")
    print()


if __name__ == "__main__":
    main()
