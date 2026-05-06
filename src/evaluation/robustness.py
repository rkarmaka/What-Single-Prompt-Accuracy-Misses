"""
Prompt robustness metrics.

A model is *robust* if its accuracy is stable across the 5 stress-suite prompt
variants for a given task. Two complementary metrics are reported:

Spread (primary)
    best_accuracy − worst_accuracy across all prompt variants.
    From: "Towards LLMs Robustness to Changes in Prompt Format" (NAACL 2025).
    Interpretable for practitioners: a Spread of 0.15 means the same model
    on the same task swings 15 percentage points depending on how you phrase
    the instruction — a concrete production risk.

Mean ± Std (secondary)
    Average accuracy and standard deviation across variants.
    Std is less interpretable than Spread but useful for statistical comparisons.

Both are computed per (model, task, dataset) combination — one value per row
in the final metrics_summary.csv.

Key hypothesis being tested (RQ3)
----------------------------------
Robustness is *not* monotonically correlated with model size within the 1–9B
range. Some smaller models from stronger training families (Phi-4-mini, Qwen)
are expected to show lower Spread than larger models from weaker families.
"""

from __future__ import annotations

import numpy as np


def compute_spread(accuracies_per_variant: dict[str, float]) -> float:
    """
    Spread = max_accuracy - min_accuracy across prompt variants.
    Higher spread = more brittle model for this task.

    Args:
        accuracies_per_variant: {variant_id: accuracy_float}
    """
    if not accuracies_per_variant:
        return float("nan")
    values = list(accuracies_per_variant.values())
    return max(values) - min(values)


def compute_robustness_stats(accuracies_per_variant: dict[str, float]) -> dict:
    """
    Full robustness summary for one model × task × dataset combination.

    Returns:
        spread, mean, std, worst_variant, best_variant, n_variants
    """
    if not accuracies_per_variant:
        return {
            "spread": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "worst_variant": None,
            "best_variant": None,
            "n_variants": 0,
        }

    values = list(accuracies_per_variant.values())
    worst = min(accuracies_per_variant, key=accuracies_per_variant.get)
    best = max(accuracies_per_variant, key=accuracies_per_variant.get)

    return {
        "spread": max(values) - min(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "worst_variant": worst,
        "best_variant": best,
        "n_variants": len(values),
        "per_variant": accuracies_per_variant,
    }
