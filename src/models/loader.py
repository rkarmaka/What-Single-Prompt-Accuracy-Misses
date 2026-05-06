"""
Model loader and inference wrapper using vLLM.

Classes
-------
ModelConfig     — dataclass holding model metadata from configs/models.yaml
InferenceResult — dataclass holding one generation's output + log-probs + timing
ModelRunner     — wraps an LLM instance; exposes generate(), generate_batch(),
                  and measure_throughput()

Key design choices
------------------
- temperature=0.0 by default for reproducibility across all evaluation runs.
- top_k_logprobs=20 captures enough vocabulary coverage to reliably find the
  label token (A/B/C/D, yes/no, positive/negative) in top_token_probs.
- measure_throughput() uses a fixed prompt and n_runs=10 to give a stable
  tokens/sec estimate at batch_size=1 (the standardised efficiency condition).
- GPU memory is freed between models by deleting the runner and calling
  torch.cuda.empty_cache() — see scripts/run_experiments.py.

Log-prob extraction
-------------------
vLLM returns logprobs as a dict of {token_id: Logprob} at each generation step.
We extract:
  token_logprobs       — log-prob of the chosen (argmax) token at each step
  first_token_logprob  — log-prob of the first generated token (used for ECE_token
                         on classification/MC tasks)
  top_token_probs      — decoded token → probability dict at the first step
                         (used by calibration.extract_label_confidence)
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import yaml
from vllm import LLM, SamplingParams

# vLLM v1 invokes both torch.inductor and Triton kernel compilation at startup
# regardless of enforce_eager=True.  Both default to writing into /tmp, which is
# a small tmpfs on most GPU cloud instances and fills up across sequential model
# loads.  Redirect both caches to the project .cache dir on the main disk.
# Must be set at module-load time, before any LLM() constructor call.
_CACHE_BASE = Path(__file__).parent.parent.parent / ".cache"
(_CACHE_BASE / "torchinductor").mkdir(parents=True, exist_ok=True)
(_CACHE_BASE / "triton").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE_BASE / "torchinductor"))
os.environ.setdefault("TRITON_CACHE_DIR",        str(_CACHE_BASE / "triton"))


def _query_vram_gb() -> float:
    """Query actual GPU VRAM usage via nvidia-smi.

    vLLM manages its own CUDA memory pool outside PyTorch's allocator, so
    torch.cuda.max_memory_allocated() always returns 0 when vLLM is active.
    nvidia-smi reports what the driver actually sees.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        # Returns one line per GPU (MiB); take the first GPU
        mib = float(out.strip().splitlines()[0])
        return mib / 1024.0
    except Exception:
        return 0.0


@dataclass
class ModelConfig:
    id: str
    name: str
    hf_path: str
    size_b: float
    family: str
    variant: str          # "instruct" or "base"
    dtype: str = "bfloat16"
    max_model_len: int = 4096
    use_chat_template: bool = False  # apply tokenizer chat template before inference


@dataclass
class InferenceResult:
    prompt: str
    text: str                         # generated text
    token_logprobs: list[float]       # log-probs of generated tokens
    first_token_logprob: float        # log-prob of first generated token
    top_token_probs: dict[str, float] # top-k token probabilities at first position
    latency_s: float                  # wall-clock inference time in seconds
    prompt_tokens: int
    output_tokens: int


def load_model_configs(config_path: str, ablation: bool = False) -> list[ModelConfig]:
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    configs = []
    for m in raw.get("models", []):
        if m.get("include", True):
            configs.append(ModelConfig(**{k: v for k, v in m.items() if k != "include"}))

    if ablation:
        for m in raw.get("ablation", []):
            configs.append(ModelConfig(**{k: v for k, v in m.items() if k != "include"}))

    return configs


class ModelRunner:
    def __init__(
        self,
        config: ModelConfig,
        gpu_memory_utilization: float = 0.90,
        max_logprobs: int = 200,
    ):
        self.config = config
        self._llm = LLM(
            model=config.hf_path,
            dtype=config.dtype,
            max_model_len=config.max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            enforce_eager=True,   # required on Colab: Drive FUSE strips ptxas execute bit
            # vLLM caps per-request `logprobs` at `max_logprobs` (engine default = 20).
            # Bumped to 200 so generate_mc_confidence() can return full label-set
            # coverage on 10-choice MMLU-Pro; see paper §4.1 top-k truncation fix.
            max_logprobs=max_logprobs,
        )
        self._tokenizer = self._llm.get_tokenizer()

    def teardown(self) -> None:
        """Explicitly release GPU memory held by the vLLM engine.

        vLLM pre-allocates a fixed KV-cache block at startup and holds it
        through Python's garbage collector — a plain `del runner` does not
        free it.  Calling teardown() before del ensures the next model loads
        into a clean GPU state and avoids OOM on sequential multi-model runs.
        """
        import gc

        # Shut down vLLM's tensor-parallel process group if it was initialised.
        # destroy_model_parallel() is a no-op when tensor_parallel_size=1.
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except (ImportError, Exception):
            pass  # older vLLM versions may not expose this symbol

        # Drop the LLM object and flush the CUDA caching allocator.
        del self._llm
        self._llm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k_logprobs: int = 20,
    ) -> InferenceResult:
        results = self.generate_batch([prompt], max_new_tokens, temperature, top_k_logprobs)
        return results[0]

    def _apply_chat_template(self, prompt: str) -> str:
        """Wrap raw prompt text in the model's chat template.

        Used for models (e.g. SmolLM2) whose tokenizer requires explicit
        <|im_start|>/<|im_end|> formatting.  Other models handle raw prompts
        fine — this path is opt-in via ModelConfig.use_chat_template=True.
        """
        messages = [{"role": "user", "content": prompt}]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k_logprobs: int = 20,
    ) -> list[InferenceResult]:
        if self.config.use_chat_template:
            prompts = [self._apply_chat_template(p) for p in prompts]

        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            logprobs=top_k_logprobs,   # return top-k logprobs at each position
            prompt_logprobs=None,
        )

        t0 = time.perf_counter()
        outputs = self._llm.generate(prompts, sampling_params)
        elapsed = time.perf_counter() - t0

        results = []
        per_prompt_latency = elapsed / len(prompts)

        for output in outputs:
            completion = output.outputs[0]
            text = completion.text
            token_logprobs_raw = completion.logprobs or []
            generated_token_ids = completion.token_ids  # actual tokens that were sampled

            # Extract log-prob of the *actually generated* token at each step.
            # We use generated_token_ids as the ground truth — not argmax over the
            # logprobs dict — because at temp=0 the sampled token and argmax should
            # agree, but using the actual token ID is always correct.
            token_logprobs: list[float] = []
            for step_idx, step_logprobs in enumerate(token_logprobs_raw):
                if not step_logprobs:
                    token_logprobs.append(float("-inf"))
                    continue
                actual_tid = generated_token_ids[step_idx] if step_idx < len(generated_token_ids) else None
                if actual_tid is not None and actual_tid in step_logprobs:
                    token_logprobs.append(step_logprobs[actual_tid].logprob)
                else:
                    # Fallback: highest log-prob in the returned top-k
                    best = max(step_logprobs.values(), key=lambda lp: lp.logprob)
                    token_logprobs.append(best.logprob)

            # Top-k token probabilities at the first generation step.
            # Used by calibration.extract_label_confidence() to find the
            # probability assigned to the correct label token (A/B/C/D, etc.).
            top_token_probs: dict[str, float] = {}
            if token_logprobs_raw and token_logprobs_raw[0]:
                import math
                # Find the first generation step whose sampled token is non-whitespace.
                # Some models (e.g. Qwen) emit a leading "\n" before the answer token;
                # using step 0 in those cases captures the newline's distribution rather
                # than the answer letter's distribution, producing near-zero confidence
                # for the correct label even when the model is almost certain.
                first_meaningful_step = 0
                for _step, _tid in enumerate(generated_token_ids):
                    if self._tokenizer.decode([_tid]).strip():
                        first_meaningful_step = _step
                        break

                first_step = token_logprobs_raw[first_meaningful_step]
                for tid, lp_obj in first_step.items():
                    decoded = self._tokenizer.decode([tid]).strip()
                    if decoded:  # skip whitespace-only tokens
                        prob = math.exp(lp_obj.logprob)
                        # Keep the highest probability when multiple token IDs decode
                        # to the same string after stripping (e.g. "A" and " A" both
                        # strip to "A"). Taking max prevents a low-prob variant from
                        # overwriting the high-prob one due to dict iteration order.
                        if prob > top_token_probs.get(decoded, 0.0):
                            top_token_probs[decoded] = prob

            first_logprob = token_logprobs[first_meaningful_step] if token_logprobs else float("-inf")
            prompt_tokens = len(output.prompt_token_ids)
            output_tokens = len(generated_token_ids)

            results.append(InferenceResult(
                prompt=output.prompt,
                text=text,
                token_logprobs=token_logprobs,
                first_token_logprob=first_logprob,
                top_token_probs=top_token_probs,
                latency_s=per_prompt_latency,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
            ))

        return results

    def generate_mc_confidence(
        self,
        prompt: str,
        top_k_logprobs: int = 200,
    ) -> dict[str, float]:
        """
        Return the model's next-token probability distribution as a
        token → probability dict, using a dedicated single-token generation.

        Used exclusively for ECE_token on MC tasks.  Reading P(label letter)
        from step 0 of a free-text generation is unreliable: when the model
        generates "Based on..." instead of "A", the first meaningful step is
        not a label token and P("A") ≈ 0 even though the model is correct.
        A dedicated max_tokens=1 call has exactly one generation step, so
        there is no first_meaningful_step ambiguity — step 0 always holds
        P(next token | prompt) directly.

        top_k_logprobs=200 is chosen so the returned window contains the full
        label set for high-cardinality MC (10-choice MMLU-Pro); at temp=0 the
        latency cost vs logprobs=20 is ~1–2%.  The caller may still observe
        coverage < k on cells where the model's first-token mass disperses
        across CoT/reasoning tokens; count_labels_covered() exposes this.

        No logit_bias is applied: the natural distribution is preserved.

        Returns:
            top_token_probs: decoded_token → probability, same format as
            InferenceResult.top_token_probs.
        """
        import math
        if self.config.use_chat_template:
            prompt = self._apply_chat_template(prompt)
        sampling_params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=top_k_logprobs,
        )
        outputs = self._llm.generate([prompt], sampling_params)
        completion = outputs[0].outputs[0]
        step_logprobs = (completion.logprobs or [{}])[0]

        top_token_probs: dict[str, float] = {}
        for tid, lp_obj in step_logprobs.items():
            decoded = self._tokenizer.decode([tid]).strip()
            if decoded:
                prob = math.exp(lp_obj.logprob)
                if prob > top_token_probs.get(decoded, 0.0):
                    top_token_probs[decoded] = prob
        return top_token_probs

    def measure_throughput(self, prompt: str, n_runs: int = 10) -> dict:
        """
        Measure per-request latency and tokens/sec at batch_size=1.

        Runs the same prompt n_runs times *sequentially* (one request at a time)
        to simulate the single-query deployment condition used in the paper.
        Reports the mean across runs.

        Returns tokens_per_sec, mean_latency_s, peak_vram_gb.
        """
        sampling_params = SamplingParams(max_tokens=128, temperature=0.0)
        latencies: list[float] = []
        token_counts: list[int] = []

        for _ in range(n_runs):
            t0 = time.perf_counter()
            outputs = self._llm.generate([prompt], sampling_params)
            latencies.append(time.perf_counter() - t0)
            token_counts.append(len(outputs[0].outputs[0].token_ids))

        mean_tokens = sum(token_counts) / len(token_counts)
        mean_latency = sum(latencies) / len(latencies)

        return {
            "tokens_per_sec": mean_tokens / mean_latency,
            "mean_latency_s": mean_latency,
            "mean_output_tokens": mean_tokens,
            "n_runs": n_runs,
            "vram_gb": _query_vram_gb(),
        }
