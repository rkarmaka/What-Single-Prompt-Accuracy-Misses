"""
Standalone VRAM measurement script.

Loads each model with vLLM (same settings as run_experiments.py), runs one
dummy inference, records peak VRAM via nvidia-smi, then patches the existing
efficiency.json files with the correct vram_gb values.

Why a separate script: the full experiment runs loaded/unloaded models
sequentially and torch.cuda.max_memory_allocated() returned 0 because vLLM
uses its own CUDA memory pool outside PyTorch's allocator.

Usage:
    python scripts/measure_vram.py
    python scripts/measure_vram.py --dry-run   # print without patching JSONs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")  # loads HF_TOKEN for gated models (Llama, Gemma)

from src.models.loader import load_model_configs

RESULTS_DIR = ROOT / "results" / "full"
DUMMY_PROMPT = "What is the capital of France? Answer in one word."


def query_vram_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def measure_model_vram(hf_path: str, dtype: str = "bfloat16") -> float:
    """Load model, run dummy inference, return peak VRAM in GB."""
    from vllm import LLM, SamplingParams

    # Baseline before loading
    baseline_mib = query_vram_mib()

    llm = LLM(
        model=hf_path,
        dtype=dtype,
        enforce_eager=True,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
    )

    # Warm-up inference
    llm.generate([DUMMY_PROMPT], SamplingParams(max_tokens=16, temperature=0.0))
    time.sleep(1)

    peak_mib = query_vram_mib()

    # Explicit cleanup — must destroy vLLM engine before del, otherwise the
    # KV-cache allocation is not released and the next model load will OOM.
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except (ImportError, Exception):
        pass
    del llm
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    time.sleep(2)

    return peak_mib / 1024.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="Print values without patching JSONs")
    p.add_argument("--models", nargs="+", help="Subset of model IDs to measure")
    args = p.parse_args()

    configs = load_model_configs(ROOT / "configs" / "models.yaml")
    if args.models:
        configs = [c for c in configs if c.id in args.models]

    print(f"Measuring VRAM for {len(configs)} models...\n")

    results = {}
    for cfg in configs:
        eff_path = RESULTS_DIR / cfg.id / "efficiency.json"
        if not eff_path.exists():
            print(f"  [{cfg.id}] no efficiency.json — skipping")
            continue

        print(f"  Loading {cfg.id} ({cfg.size_b}B)...", end=" ", flush=True)
        try:
            vram_gb = measure_model_vram(cfg.hf_path, cfg.dtype)
            print(f"{vram_gb:.2f} GB")
            results[cfg.id] = vram_gb
        except Exception as e:
            print(f"ERROR: {e}")
            results[cfg.id] = None

    print("\nResults:")
    for model_id, vram in results.items():
        status = f"{vram:.2f} GB" if vram is not None else "FAILED"
        print(f"  {model_id:<32} {status}")

    if args.dry_run:
        print("\n--dry-run: not patching efficiency.json files.")
        return

    print("\nPatching efficiency.json files...")
    for model_id, vram in results.items():
        if vram is None:
            continue
        eff_path = RESULTS_DIR / model_id / "efficiency.json"
        with open(eff_path) as f:
            data = json.load(f)
        data["vram_gb"] = round(vram, 2)
        with open(eff_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Patched {eff_path.relative_to(ROOT)}")

    print("\nDone. Re-run build_tables.py to regenerate efficiency_table.csv.")


if __name__ == "__main__":
    main()
