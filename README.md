# What Single-Prompt Accuracy Misses

A Multi-Variant Reliability Audit of Language Models — companion code, configs, and outputs for:

> Karmakar, R. and Chatterjee, J. (2026). *What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models.* arXiv:2605.02038. [https://arxiv.org/abs/2605.02038](https://arxiv.org/abs/2605.02038)

---

## What this repo contains

The harness audits 15 open-weight small language models (1–8B) on five classification and reasoning benchmarks under five prompt variants per instance. For every (model × dataset × variant) cell it records:

- accuracy
- token-probability calibration (`ECE_token`, both raw and label-set–normalised)
- verbal-confidence calibration (`ECE_verbal`)
- verbal parse rate (`VPR`)
- prompt-perturbation spread

The paper draws three findings from these cells:

1. **Where the instruction sits changes classification accuracy by tens of points.** Moving the task instruction off a one-sentence input (`instruction_reorder`) costs accuracy in every AG News and SST-2 cell: 0.061 to 0.471, with all 10 paired bootstrap CIs strictly above zero. `instruction_reorder` is never the best of the four variants in any of the 25 cells. On the reasoning benchmarks the same move does nothing (−0.063 to +0.043). Reproduce with `scripts/make_ordering_figure.py`.
2. **Confidence signals are fragile.** On MMLU-Pro, every primary instruct model verbally reports confidence 60–78 points above accuracy and 25–60 points above token-probability confidence on the same rows; `ECE_gap = ECE_verbal − ECE_token` is positive for every model (+0.286 to +0.582). VPR can collapse for a single model on a single prompt variant (Mistral-7B-Instruct under `surface_paraphrase` falls below the 0.80 inclusion threshold on every dataset).
3. **Prompt robustness is real but parameter count is a poor proxy for it.** Across 10 instruct models in the 1–7.6B range, the Spearman correlation between size and prompt-perturbation spread ranges from −0.244 to +0.474 across benchmarks; none reaches 0.50 in absolute value.

The paper also reports two evaluation-side artefacts found in this harness itself: switching `ECE_token` from a raw-probability to a label-set–normalised definition shifts per-cell calibration by a mean absolute 0.149, and pairing a chain-of-thought `format_change` prompt with a first-character evaluator collapses ARC-Challenge accuracy by 72–88% across all five primary models (both repair paths recover 93.8% and 102.7% of the lost accuracy, so the failure is evaluator-side, not model-side). Reproduce the rescoring with `scripts/rederive_all.py`.

---

## Project structure

```
.
├── configs/
│   ├── models.yaml            # 15 open-weight models (primary 5 + supplementary 10)
│   ├── datasets.yaml          # 5 benchmarks: SST-2, MNLI, AG News, ARC-Challenge, MMLU-Pro
│   └── verbal_suffixes.yaml   # Verbal-confidence elicitation prompts
│
├── src/
│   ├── data/loaders.py        # Dataset loaders → standardised Example objects
│   ├── models/loader.py       # vLLM wrapper: inference + log-probs + throughput
│   ├── evaluation/            # calibration.py, robustness.py, efficiency.py
│   └── prompts/               # 5 prompt variants per task + template renderer
│
├── scripts/
│   ├── inspect_datasets.py    # Validate all dataset loaders
│   ├── run_pilot.py           # Smoke test on a small subset
│   ├── run_experiments.py     # Full experiment runner
│   ├── analyze_results.py     # Compute metrics + assemble metrics_summary.csv
│   ├── compute_bootstrap_ci.py
│   ├── build_tables.py
│   ├── build_observations.py
│   ├── build_observation_figures.py
│   ├── build_signed_confidence.py
│   ├── build_alt_phrasing_tables.py
│   ├── rederive_all.py         # Re-score every cell under one canonical extractor
│   ├── make_ordering_figure.py # Finding 1: paired instruction-placement effect
│   ├── make_paper_figures.py   # Paper figures from results/tables/
│   ├── test_h1_significance.py
│   └── measure_vram.py
│
├── tests/                     # Unit + integration tests
│
├── results/
│   ├── full/                  # Per-model/task summary.json + per_example.jsonl
│   ├── figures/               # Paper figures (PDF)
│   ├── tables/                # Paper tables (CSV)
│   └── metrics_summary.csv    # All metrics in one flat table
│
└── data/                      # Optional local data overrides (gitignored)
```

---

## Tasks and benchmarks

| Category | Datasets |
|---|---|
| Classification | SST-2, MNLI, AG News |
| Reasoning      | ARC-Challenge, MMLU-Pro |

500 examples per (model, dataset, prompt variant) cell. Multiple-choice tasks are scored from the first generated character; alternative evaluators (regex re-parse, vLLM `guided_choice` constrained decoding) are reported in the ARC-Challenge repair analysis.

---

## Models

**Primary set (main-text claims, 5 instruct models):**

| Model | Size | HF path |
|---|---|---|
| Llama 3.2 3B Instruct | 3.2B | `meta-llama/Llama-3.2-3B-Instruct` |
| Phi-4 Mini Instruct | 3.8B | `microsoft/Phi-4-mini-instruct` |
| Gemma 3 4B Instruct | 4.0B | `google/gemma-3-4b-it` |
| Mistral 7B Instruct v0.3 | 7.2B | `mistralai/Mistral-7B-Instruct-v0.3` |
| Qwen 2.5 7B Instruct | 7.6B | `Qwen/Qwen2.5-7B-Instruct` |

**Supplementary set (used to widen robustness analysis to 10 instruct models for Finding 3, plus base/instruct pairs for ablations).** See `configs/models.yaml` for the full list of 15 entries (Llama 3.2 1B + 3B base/instruct, Gemma 3 1B + 4B base/instruct, SmolLM2 1.7B Instruct, Qwen 2.5 3B base/instruct, DeepSeek-R1-Distill-Qwen-7B).

---

## Prompt-variant suite

Each task instance is run under five fixed perturbations, named for the operational change they emulate:

| Variant | Perturbs |
|---|---|
| `surface_paraphrase` | Phrasing of the task instruction |
| `instruction_reorder` | Order of instruction components |
| `fewshot_3` | In-context examples (3-shot) |
| `format_change` | Output format (chain-of-thought elicitation in reasoning tasks) |
| `implicit_framing` | Task framing — task is implied rather than stated |

Exact templates live under `src/prompts/`.

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+, CUDA 12.x. The paper's runs use bfloat16 on a single NVIDIA L4 (23.7 GB VRAM); 7B models fit with `max_model_len=4096`.

```bash
# Validate dataset loaders
python scripts/inspect_datasets.py

# Smoke test (small sample, subset of models)
python scripts/run_pilot.py --n 20
```

---

## Reproducing the paper's runs

```bash
# Full experiment suite (all 15 models × 5 datasets × 5 variants)
python scripts/run_experiments.py

# Restrict by model or task
python scripts/run_experiments.py --models phi-4-mini-instruct
python scripts/run_experiments.py --tasks reasoning
```

Runs are resumable: if `results/full/<model>/<task>/<dataset>/summary.json` exists, that cell is skipped. Random seed is 42 throughout. Token-level confidence uses `max_tokens=1` with `logprobs=200`. Verbal confidence is collected in a follow-up call under two structurally distinct elicitation phrasings (decimal `[0,1]` primary, percentage interrogative for the cross-phrasing replication). VPR threshold for inclusion in calibration aggregation is 0.80. ECE uses equal-width binning with `n_bins=10`.

---

## Reproducing the paper's tables and figures

```bash
# 1. Aggregate per-cell metrics into a flat table
python scripts/analyze_results.py            # → results/metrics_summary.csv

# 2. Build paper tables
python scripts/build_tables.py
python scripts/build_alt_phrasing_tables.py
python scripts/build_signed_confidence.py
python scripts/compute_bootstrap_ci.py

# 3. Re-score every cell under one canonical extractor (evaluator artefacts)
python scripts/rederive_all.py               # → results/tables/rederived_*.csv

# 4. Build paper figures
python scripts/build_observations.py
python scripts/build_observation_figures.py
python scripts/make_paper_figures.py         # → results/figures/
python scripts/make_ordering_figure.py       # → Finding 1 figure + ordering_effect.csv

# 5. H1 significance tests
python scripts/test_h1_significance.py
```

Both `make_paper_figures.py` and `make_ordering_figure.py` resolve their inputs
relative to this repository. Override with `SLM_TABLES` / `SLM_RESULTS` to point
them at a copy of the data elsewhere, and `FIG_OUT` to redirect the figures.

The pre-computed outputs from the paper's runs are checked in under
`results/figures/` and `results/tables/`. This repository carries the five
benchmarks the paper reports — SST-2, MNLI, AG News, ARC-Challenge and MMLU-Pro.

---

## Output format

Each cell produces two files under `results/full/<model_id>/<task>/<dataset>/`.

`summary.json` — aggregated metrics per prompt variant and across variants.

`per_example.jsonl` — one line per example, with the prompt rendered, generated text, top-200 first-token logprobs, parsed verbal confidence (when present), and the predicted/gold labels under each scoring rule. Retaining full generations is what makes alternative evaluators (regex re-parse, constrained decoding) re-runnable post-hoc without re-generating.

---

## Citation

```bibtex
@article{karmakar2026singleprompt,
  title   = {What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models},
  author  = {Karmakar, Ranit and Chatterjee, Jayita},
  journal = {arXiv preprint arXiv:2605.02038},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.02038}
}
```
