# SLM Task-Capability Profiling

Empirical benchmarking framework for evaluating small language models (1–9B parameters) across NLP task types, with a focus on **calibration** and **prompt robustness** — dimensions missing from existing SLM evaluations.

Companion to the paper:
> *"Profiling Small Language Models Across Task Types: Accuracy, Calibration, Robustness, and Efficiency"*

---

## What This Measures

| Dimension | Metric | Why it matters |
|---|---|---|
| Accuracy | F1, exact match, accuracy | Task performance |
| Calibration | ECE_token, ECE_verbal, ECE_gap | Does the model know when it's wrong? |
| Prompt robustness | Spread, mean ± std | Does performance hold when prompts change? |
| Efficiency | tokens/sec, peak VRAM | Deployment cost |

**The flagship measurement** is ECE_gap = ECE_verbal − ECE_token: the difference between token-probability confidence and verbalized confidence. A large positive gap indicates that instruction tuning has distorted the model's uncertainty signals — and this gap varies by task type.

---

## Project Structure

```
.
├── configs/
│   ├── models.yaml          # 6 instruct models + ablation pair (Qwen 2.5 3B base/instruct)
│   ├── datasets.yaml        # 3 task categories, 8 datasets, contamination flags
│   └── verbal_suffixes.yaml # Verbalised-confidence elicitation prompts
│
├── src/
│   ├── data/loaders.py      # Dataset loaders → standardised Example objects
│   ├── models/loader.py     # vLLM wrapper: inference + log-probs + throughput
│   ├── evaluation/          # calibration.py, robustness.py, efficiency.py
│   └── prompts/             # 5 prompt variants per task + template renderer
│
├── scripts/
│   ├── inspect_datasets.py  # Validate all dataset loaders
│   ├── run_pilot.py         # 2 tasks × 3 models validation run
│   ├── run_experiments.py   # Full experiment runner
│   ├── analyze_results.py   # Compute metrics + generate plots
│   └── build_*.py, compute_bootstrap_ci.py, ...   # Table/figure builders
│
├── tests/                   # Unit + integration tests
│
├── results/
│   ├── full/                # Per-model/task summary.json + per_example.jsonl
│   ├── pilot/               # Pilot run outputs
│   ├── figures/             # Paper figures (PDF + PNG)
│   ├── tables/              # Paper tables (CSV)
│   └── metrics_summary.csv  # All metrics in one flat table
│
└── data/                    # Optional local data (gitignored; e.g. livebench_reasoning.jsonl)
```

---

## Task Coverage

| Category | Datasets | Calibration |
|---|---|---|
| Classification | SST-2, MNLI, AG News | ECE_token + ECE_verbal |
| QA | SQuAD 2.0, TriviaQA | ECE_token + ECE_verbal |
| Reasoning | ARC-Challenge, MMLU-Pro, LiveBench* | ECE_token + ECE_verbal |

*LiveBench requires a manual download step — see [Setup](#setup).

**Contamination audit:** MMLU vs. MMLU-CF comparison for one model, reported as a methodology check.

---

## Models

| Model | Size | Family | HF Path |
|---|---|---|---|
| Llama 3.2 3B Instruct | 3.2B | Meta | `meta-llama/Llama-3.2-3B-Instruct` |
| Qwen 2.5 7B Instruct | 7.6B | Alibaba | `Qwen/Qwen2.5-7B-Instruct` |
| Phi-4 Mini Instruct | 3.8B | Microsoft | `microsoft/Phi-4-mini-instruct` |
| Gemma 3 2B Instruct | 2.0B | Google | `google/gemma-3-2b-it` |
| Mistral 7B Instruct v0.3 | 7.2B | Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |
| SmolLM2 1.7B Instruct | 1.7B | HuggingFace | `HuggingFaceTB/SmolLM2-1.7B-Instruct` |

**Ablation pair** (base vs. instruct): `Qwen/Qwen2.5-3B` and `Qwen/Qwen2.5-3B-Instruct`.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.10+, CUDA 12.x, and ~24GB VRAM for 7B models in bfloat16.

### 2. Verify datasets load correctly

```bash
python scripts/inspect_datasets.py
```

All 9 datasets should pass. LiveBench will show as empty with instructions — this is expected.

### 3. LiveBench loads automatically

LiveBench is publicly available on HuggingFace at `livebench/reasoning` and loads
automatically with no extra steps. If HF is unavailable, place a local JSONL file at
`data/livebench_reasoning.jsonl` as a fallback.

### 4. Run the pilot

```bash
# Quick smoke test (20 examples, 3 models, 2 tasks)
python scripts/run_pilot.py --n 20

# Full pilot (200 examples)
python scripts/run_pilot.py
```

---

## Running Experiments

```bash
# Full experiment suite (all models, all tasks)
python scripts/run_experiments.py

# Single model
python scripts/run_experiments.py --models phi-4-mini

# Single task
python scripts/run_experiments.py --tasks reasoning

# Base vs. instruct ablation
python scripts/run_experiments.py --ablation

# Contamination audit (Qwen 2.5 7B on MMLU vs. MMLU-CF)
python scripts/run_experiments.py --contamination-audit
```

Experiments are resumable — if `results/full/<model>/<task>/<dataset>/summary.json` exists, that run is skipped.

---

## Analysing Results

```bash
python scripts/analyze_results.py
```

Outputs:
- `results/metrics_summary.csv` — all metrics in one flat table
- `results/figures/ece_gap_by_task.pdf` — flagship calibration plot
- `results/figures/robustness_vs_size.pdf` — Spread vs. model size
- `results/figures/pareto.pdf` — accuracy vs. tokens/sec Pareto frontier

---

## Output Format

Each experiment produces two files under `results/full/<model_id>/<task>/<dataset>/`:

**`summary.json`** — metrics per prompt variant:
```json
{
  "model": "phi-4-mini",
  "task": "reasoning",
  "dataset": "arc_challenge",
  "per_variant": {
    "surface_paraphrase": {
      "accuracy": 0.812,
      "ece_token": 0.143,
      "ece_verbal": 0.271,
      "ece_gap": 0.128,
      "verbal_parse_rate": 0.94,
      "n_examples": 500,
      "failure_mode": "User rephrases query slightly"
    }
  },
  "robustness": {
    "spread": 0.063,
    "mean": 0.784,
    "std": 0.021,
    "worst_variant": "implicit_framing",
    "best_variant": "fewshot_3"
  }
}
```

**`per_example.jsonl`** — one line per example with raw predictions and confidences.

---

## Prompt Stress Suite

Each task has 5 prompt variants, each tied to a real production failure mode:

| Variant | Failure mode |
|---|---|
| `surface_paraphrase` | User rephrases query slightly |
| `instruction_reorder` | System prompt restructured by template change |
| `fewshot_3` | Downstream engineer adds few-shot examples |
| `format_change` | Output format standardisation change |
| `implicit_framing` | Ambiguous task description in production |

---

## Key Design Decisions

- **ECE scoped to unambiguous correctness tasks only.** Summarisation is excluded to avoid shaky ECE claims over free-form outputs.
- **Verbal confidence uses a structured elicitation prompt.** See `calibration.py:VERBAL_PROMPT_SUFFIX`. If parse rate drops below 70% for any model, a fallback prompt is used.
- **GSM8K is secondary only.** Confirmed contaminated for Qwen/Llama families. Retained for comparison with prior work but labelled accordingly.
- **All results are resumable.** Re-running a script skips completed experiments automatically.

---

## Citing This Work

```bibtex
@article{slm-profiling-2026,
  title   = {Profiling Small Language Models Across Task Types:
             Accuracy, Calibration, Robustness, and Efficiency},
  year    = {2026},
  note    = {Under submission}
}
```
