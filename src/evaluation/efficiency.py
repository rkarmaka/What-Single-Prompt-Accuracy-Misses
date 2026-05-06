"""
Efficiency metrics: tokens/sec throughput and peak VRAM.

Standardisation conditions (applied in ModelRunner.measure_throughput):
    batch_size   = 1  (single-query latency, typical production condition)
    context_len  = ~256 tokens input
    n_runs       = 10  (averaged for stability)
    temperature  = 0.0
    max_new_tok  = 128

These fixed conditions make throughput numbers comparable across models.
Results feed into the Pareto frontier plot (accuracy vs. tokens/sec per
task category) in analyze_results.py.

Note: throughput is hardware-specific. All results in the paper are measured
on a single NVIDIA GPU with 24GB VRAM. Numbers will differ on other hardware.
"""

from __future__ import annotations

import torch


def compute_efficiency_stats(throughput_results: list[dict]) -> dict:
    """
    Aggregate efficiency measurements from multiple runs.

    Args:
        throughput_results: list of dicts from ModelRunner.measure_throughput()

    Returns:
        mean_tokens_per_sec, std_tokens_per_sec, peak_vram_gb
    """
    if not throughput_results:
        return {"mean_tokens_per_sec": float("nan"), "std_tokens_per_sec": float("nan"), "peak_vram_gb": float("nan")}

    tps = [r["tokens_per_sec"] for r in throughput_results]
    vram = max(r["vram_gb"] for r in throughput_results)

    import numpy as np
    return {
        "mean_tokens_per_sec": float(np.mean(tps)),
        "std_tokens_per_sec": float(np.std(tps)),
        "peak_vram_gb": vram,
    }


def get_current_vram_gb() -> float:
    """Return current peak VRAM in GB.

    Uses memory_reserved() (total memory held by the caching allocator) rather
    than max_memory_allocated() (bytes actually in use).  The reserved metric
    is more stable and matches what nvidia-smi reports, whereas allocated can
    read as 0 when vLLM manages its own CUDA context.
    """
    if torch.cuda.is_available():
        # memory_reserved is what the CUDA allocator has claimed from the OS —
        # this is visible to nvidia-smi and gives a non-zero reading even when
        # vLLM allocates directly via its own memory pool.
        reserved = torch.cuda.memory_reserved() / 1e9
        if reserved > 0:
            return reserved
        # Fallback: max_memory_allocated (may still be 0 in subprocess contexts)
        return torch.cuda.max_memory_allocated() / 1e9
    return 0.0
