"""
Percentile bootstrap confidence intervals for paper headline statistics.

Used by scripts/compute_bootstrap_ci.py to attach CIs to:
  - D1 mean |Δ| per variant (cell-level resample of |Δ| values)
  - D2 ECE_gap per primary model on MMLU-Pro (example-level resample within
    (model, variant); pooled across variants passing VPR ≥ 0.80)
  - D3 Mistral-7B VPR per cell (example-level resample)
  - D4 format_change accuracy drop per (model, dataset) (paired example-level
    resample of surface_paraphrase vs format_change correctness)
  - D5 prompt-perturbation spread (legacy — see compute_bootstrap_ci.py)

Design choices
--------------
- Percentile method (not BCa) for simplicity; n_resamples=1000 is sufficient
  for the ±0.01 CI width we report in the paper.
- Per-metric resampling units differ (cell vs example vs paired example)
  so the public API is a single generic resampler that takes a `statistic_fn`
  and optional `paired_indices` for paired designs.
- Deterministic: every metric uses the same seed (42) so the paper's reported
  CIs are reproducible from per_example.jsonl + this module.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def bootstrap_percentile_ci(
    data: Sequence,
    statistic_fn: Callable[[Sequence], float],
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for an arbitrary statistic over a 1-D sample.

    The sample axis is 0.  For paired data (e.g. D4's surface_paraphrase vs
    format_change correctness at the same example id), pass a list of tuples
    or a 2-D array and have `statistic_fn` consume the full row — resampling
    happens at the row (example) level so pairing is preserved.

    Args:
        data: length-n sample.  Any indexable container.
        statistic_fn: function mapping a length-n resample back to a scalar.
        n_resamples: number of bootstrap resamples (default 1000).
        seed: RNG seed for reproducibility.
        alpha: two-sided miscoverage (0.05 → 95% CI).

    Returns:
        (ci_lo, ci_hi) — both float; NaN if sample is empty.
    """
    n = len(data)
    if n == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    # Convert data to a numpy array for fast fancy indexing when possible;
    # fall back to list-comprehension resampling for heterogeneous rows.
    try:
        arr = np.asarray(data)
        fancy = arr.ndim >= 1 and arr.dtype != object
    except Exception:
        arr = None
        fancy = False

    boots = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if fancy:
            sample = arr[idx]
        else:
            sample = [data[int(i)] for i in idx]
        boots[b] = statistic_fn(sample)

    lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def ece_from_rows(rows: Sequence, conf_key: str, n_bins: int = 10) -> float:
    """Compute ECE from a sequence of row dicts.

    Each row must expose `conf_key` (float in [0,1] or None) and "correct" (bool).
    Rows with conf=None are dropped (mirrors compute_ece_verbal behaviour).
    """
    vals: list[tuple[float, int]] = []
    for r in rows:
        c = r.get(conf_key)
        if c is None:
            continue
        vals.append((float(c), int(bool(r.get("correct", False)))))
    if not vals:
        return float("nan")

    confs = np.array([v[0] for v in vals])
    corrs = np.array([v[1] for v in vals], dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs < hi) if i < n_bins - 1 else (confs >= lo) & (confs <= hi)
        if not mask.any():
            continue
        avg_conf = confs[mask].mean()
        avg_acc = corrs[mask].mean()
        ece += (mask.sum() / n) * abs(avg_acc - avg_conf)
    return float(ece)


def vpr_from_rows(rows: Sequence) -> float:
    """Fraction of rows with non-None conf_verbal."""
    if not rows:
        return float("nan")
    return float(sum(1 for r in rows if r.get("conf_verbal") is not None) / len(rows))


def accuracy_from_rows(rows: Sequence) -> float:
    if not rows:
        return float("nan")
    return float(sum(int(bool(r.get("correct", False))) for r in rows) / len(rows))
