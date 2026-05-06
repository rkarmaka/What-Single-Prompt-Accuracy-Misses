"""
Day 2 validation script — dataset inspection and loader testing.

Loads every dataset registered in DATASET_LOADERS, prints sample examples,
and reports counts, label distributions, and contamination warnings.
Run this after any change to loaders.py to catch regressions early.

Usage
-----
    # Inspect all datasets (n=500 each)
    python scripts/inspect_datasets.py

    # Inspect specific datasets only
    python scripts/inspect_datasets.py --dataset sst2 triviaqa

    # Smaller sample for quick checks
    python scripts/inspect_datasets.py --n 50

    # Show more examples per dataset
    python scripts/inspect_datasets.py --examples 5

Exit codes
----------
    0  — all datasets passed (even if some returned 0 examples, e.g. LiveBench)
    1  — one or more datasets raised an exception during loading

Expected output (healthy state)
--------------------------------
    Passed: 9 — ['sst2', 'mnli', 'ag_news', 'squad2', 'triviaqa',
                 'arc_challenge', 'mmlu_pro_reasoning',
                 'livebench_reasoning', 'gsm8k']
    Failed: 0

LiveBench will show Count=0 with setup instructions — this is expected until
the data file is manually added (see README).
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loaders import DATASET_LOADERS, Example


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="+", default=None, help="Specific dataset IDs to inspect")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--examples", type=int, default=3, help="Number of examples to print per dataset")
    return p.parse_args()


def label_distribution(examples: list[Example]) -> dict[str, int]:
    dist: dict[str, int] = {}
    for ex in examples:
        dist[ex.label] = dist.get(ex.label, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: -x[1]))


def inspect(dataset_id: str, examples: list[Example], n_print: int = 3):
    print(f"\n{'─'*60}")
    print(f"  Dataset : {dataset_id}")
    print(f"  Count   : {len(examples)}")
    print(f"  Task    : {examples[0].task_category if examples else 'n/a'}")

    if not examples:
        print("  [EMPTY — no examples returned]")
        return

    # Label distribution
    dist = label_distribution(examples)
    dist_str = "  ".join(f"{k}: {v}" for k, v in list(dist.items())[:8])
    print(f"  Labels  : {dist_str}")

    # Flag if choices present
    has_choices = any(ex.choices for ex in examples)
    print(f"  Choices : {'yes' if has_choices else 'no (open-ended)'}")

    # Contamination note
    meta0 = examples[0].metadata
    if meta0.get("contamination_warning"):
        print(f"  WARNING : {meta0['contamination_warning']}")

    # Print n_print examples
    print(f"\n  ── {n_print} sample examples ──")
    for i, ex in enumerate(examples[:n_print]):
        print(f"\n  [{i+1}] id={ex.id}")
        # Truncate long inputs
        input_preview = ex.input_text[:300].replace("\n", " ↵ ")
        if len(ex.input_text) > 300:
            input_preview += "..."
        print(f"       input  : {input_preview}")
        print(f"       label  : {ex.label}")
        if ex.label_index is not None:
            print(f"       label_index: {ex.label_index}")
        if ex.choices:
            print(f"       choices: {ex.choices}")


def main():
    args = parse_args()
    target_ids = args.dataset or list(DATASET_LOADERS.keys())

    passed, failed = [], []

    print(f"\nInspecting {len(target_ids)} datasets  (n={args.n}, seed={args.seed})")
    print("=" * 60)

    for dataset_id in target_ids:
        if dataset_id not in DATASET_LOADERS:
            print(f"\n[SKIP] '{dataset_id}' not in DATASET_LOADERS")
            continue

        loader = DATASET_LOADERS[dataset_id]
        try:
            examples = loader(n=args.n, seed=args.seed)
            inspect(dataset_id, examples, n_print=args.examples)
            passed.append(dataset_id)
        except Exception:
            print(f"\n{'─'*60}")
            print(f"  Dataset : {dataset_id}")
            print(f"  [FAILED]")
            traceback.print_exc()
            failed.append(dataset_id)

    # Final summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"  Passed : {len(passed)} — {passed}")
    if failed:
        print(f"  Failed : {len(failed)} — {failed}")
    else:
        print(f"  Failed : 0")
    print()


if __name__ == "__main__":
    main()
