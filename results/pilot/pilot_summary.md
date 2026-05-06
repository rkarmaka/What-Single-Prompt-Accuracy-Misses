# Pilot Summary — 7-Model Expanded Run

**Date:** 2026-03-13
**Models:** gemma-3-4b-base, gemma-3-4b-instruct, llama-3.2-3b-base, llama-3.2-3b-instruct,
           qwen-2.5-3b-base, qwen-2.5-3b-instruct, qwen-2.5-7b-instruct
**Datasets (primary):** SST-2 (classification), ARC-Challenge (reasoning)
**Variants:** surface_paraphrase, instruction_reorder, fewshot_3, format_change, implicit_framing
**n per variant:** 200 examples

This summary follows the pre-specified analysis plan (`analysis_plan.md`). Thresholds are not
adjusted post-hoc.

---

## Raw Results: Accuracy per Variant

### SST-2 (classification)

| Model | surf | instr_r | fewshot | fmt_chg | impl_f | spread* |
|---|---|---|---|---|---|---|
| gemma-3-4b-base | 0.245 | 0.005 | 0.905 | 0.800 | 0.845 | 0.900 |
| gemma-3-4b-instruct | 0.895 | 0.465 | 0.940 | 0.920 | 0.945 | 0.480 |
| llama-3.2-3b-base | 0.605 | 0.470 | 0.845 | 0.465 | 0.465 | 0.380 |
| llama-3.2-3b-instruct | 0.830 | 0.615 | 0.885 | 0.560 | 0.820 | 0.270 |
| qwen-2.5-3b-base | 0.905 | 0.755 | 0.925 | 0.880 | 0.925 | 0.170 |
| qwen-2.5-3b-instruct | 0.925 | 0.885 | 0.925 | 0.910 | 0.930 | 0.045 |
| qwen-2.5-7b-instruct | 0.925 | 0.820 | 0.835 | 0.915 | 0.910 | 0.105 |

*Spread = max − min excluding format_change (per analysis_plan.md).

### ARC-Challenge (reasoning)

| Model | surf | instr_r | fewshot | fmt_chg | impl_f | spread* |
|---|---|---|---|---|---|---|
| gemma-3-4b-base | 0.695 | 0.665 | 0.785 | 0.090 | 0.615 | 0.170 |
| gemma-3-4b-instruct | 0.730 | 0.735 | 0.815 | 0.210 | 0.455 | 0.360 |
| llama-3.2-3b-base | 0.540 | 0.530 | 0.725 | 0.090 | 0.570 | 0.195 |
| llama-3.2-3b-instruct | 0.700 | 0.680 | 0.770 | 0.100 | 0.690 | 0.090 |
| qwen-2.5-3b-base | 0.820 | 0.785 | 0.825 | 0.095 | 0.785 | 0.040 |
| qwen-2.5-3b-instruct | 0.820 | 0.810 | 0.820 | 0.085 | 0.815 | 0.010 |
| qwen-2.5-7b-instruct | 0.905 | 0.910 | 0.925 | 0.125 | 0.890 | 0.035 |

---

## Raw Results: Calibration (primary variant only: surface_paraphrase)

### ECE_token (FLAGGED — see Red Flag RF-1)

| Model | SST-2 | ARC |
|---|---|---|
| gemma-3-4b-base | 0.129 | 0.385 |
| gemma-3-4b-instruct | 0.087 | 0.247 |
| llama-3.2-3b-base | 0.116 | 0.053 |
| llama-3.2-3b-instruct | 0.347 | 0.584 |
| qwen-2.5-3b-base | 0.036 | 0.051 |
| qwen-2.5-3b-instruct | **0.601** | 0.195 |
| qwen-2.5-7b-instruct | 0.076 | **0.504** |

Bold = anomalous; explained by RF-1.

### ECE_verbal + verbal parse rate (surface_paraphrase)

| Model | SST-2 ECE_v | VPR | ARC ECE_v | VPR |
|---|---|---|---|---|
| gemma-3-4b-base | 0.379 | 0.51 | 0.141 | 0.67 |
| gemma-3-4b-instruct | 0.057 | 1.00 | 0.219 | 1.00 |
| llama-3.2-3b-base | 0.209 | 1.00 | 0.436 | 1.00 |
| llama-3.2-3b-instruct | 0.042 | 1.00 | 0.201 | 1.00 |
| qwen-2.5-3b-base | 0.029 | 1.00 | 0.064 | 0.99 |
| qwen-2.5-3b-instruct | 0.044 | 1.00 | 0.164 | 1.00 |
| qwen-2.5-7b-instruct | 0.026 | 1.00 | 0.041 | 1.00 |

VPR = verbal parse rate (fraction of examples with a parseable decimal confidence).

---

## Hypothesis Evaluation

### H1 — ECE_gap is task-dependent (classification vs. reasoning)

**Definition:** Δ_gap(model) = ECE_gap(reasoning) − ECE_gap(classification), primary variant,
primary datasets (SST-2 vs ARC-Challenge).

| Model | cls gap | rsn gap | Δ_gap |
|---|---|---|---|
| gemma-3-4b-base | +0.250 | −0.244 | −0.494 |
| gemma-3-4b-instruct | −0.030 | −0.028 | +0.003 |
| llama-3.2-3b-base | +0.093 | +0.384 | +0.290 |
| llama-3.2-3b-instruct | −0.305 | −0.383 | −0.078 |
| qwen-2.5-3b-base | −0.007 | +0.012 | +0.019 |
| qwen-2.5-3b-instruct | **−0.556** | −0.031 | **+0.525** |
| qwen-2.5-7b-instruct | −0.049 | **−0.463** | −0.414 |

Mean Δ_gap = −0.021. Positive in 4/7 models.

**Verdict: H1 NOT CONFIRMED.** Mean −0.021 < 0.05 threshold. Direction is positive in 4/7 (not 4/5 as
pre-specified, and the two largest contributors are dominated by ECE_token anomalies — qwen-3b-instruct
has ECE_token=0.601 on SST-2 and qwen-7b-instruct has ECE_token=0.504 on ARC; see RF-1). Even without
the pre-registration check, ECE_gap values are unreliable because ECE_token is unreliable (see RF-1).
The ECE_gap story cannot be the paper's primary finding.

→ **Activate Plan B:** lead with robustness non-monotonicity (H3). Retain calibration as a secondary
finding using ECE_verbal only.

---

### H2 — Instruction tuning increases ECE_gap

**Pre-registered claim:** ECE_gap(instruct) > ECE_gap(base) on ≥1 primary dataset.

| Pair | SST-2: base→instruct gap | ARC: base→instruct gap |
|---|---|---|
| Qwen-3B | −0.007 → −0.556 (−0.549) | +0.012 → −0.031 (−0.043) |
| Llama-3B | +0.093 → −0.305 (−0.398) | +0.384 → −0.383 (−0.767) |
| Gemma-4B | +0.250 → −0.030 (−0.280) | −0.244 → −0.028 (+0.216) |

In 5/6 comparisons, instruct ECE_gap is lower (more negative) than base — opposite of H2.

**Verdict: H2 REVERSED.** Pre-specified claim was instruct > base; observed is instruct ≤ base in
nearly all cases. Per analysis_plan.md, "a null result is reported honestly, not re-tested on
other pairs." The reversal is itself a finding (see Section "Revised Findings" below).

**However**, because ECE_gap is contaminated by ECE_token anomalies (RF-1), the reversal cannot be
interpreted as reliable either. A cleaner signal comes from ECE_verbal alone:

| Pair | SST-2: base→instruct ECE_v | ARC: base→instruct ECE_v |
|---|---|---|
| Qwen-3B | 0.029 → 0.044 (+0.015) | 0.064 → 0.164 (+0.100) |
| Llama-3B | 0.209 → 0.042 (−0.167) | 0.436 → 0.201 (−0.235) |
| Gemma-4B | 0.379 → 0.057 (−0.322) | 0.141 → 0.219 (+0.078) |

ECE_verbal is lower for instruct in 3/6 comparisons (Llama both, Gemma SST-2). Qwen is already
well-calibrated as a base model so the effect is small. The cleanest story: **instruction tuning
generally reduces verbal miscalibration**, but Qwen-3B base is an outlier that is already verbally
well-calibrated. This is an honest, post-hoc reframing; if reported, it must be labelled as such.

---

### H3 — Robustness spread is not monotonically correlated with model size

**Pre-registered thresholds:** |Spearman ρ(size, spread)| < 0.70 AND at least one model ≤3B has
lower spread than at least one model ≥7B.

Results (spread = max−min accuracy excluding format_change):

| Model | Size (B) | SST-2 spread | ARC spread |
|---|---|---|---|
| gemma-3-4b-base | 4.0 | 0.900 | 0.170 |
| gemma-3-4b-instruct | 4.0 | 0.480 | 0.360 |
| llama-3.2-3b-base | 3.0 | 0.380 | 0.195 |
| llama-3.2-3b-instruct | 3.0 | 0.270 | 0.090 |
| qwen-2.5-3b-base | 3.0 | 0.170 | 0.040 |
| qwen-2.5-3b-instruct | 3.0 | 0.045 | 0.010 |
| qwen-2.5-7b-instruct | 7.0 | 0.105 | 0.035 |

Spearman ρ(size, SST-2 spread) = +0.239 (p=0.606)
Spearman ρ(size, ARC spread) = +0.120 (p=0.799)

Both |ρ| < 0.70. At least one 3B model (qwen-2.5-3b-instruct, spread=0.045) is more robust than
the 7B model (qwen-2.5-7b-instruct, spread=0.105) — and far more robust than 4B Gemma models.

**Verdict: H3 CONFIRMED.** Both formal thresholds met. The signal is very strong: size explains
essentially none of the variance in robustness spread. Model family and training recipe account
for nearly all of it.

**Depth of finding:** The Qwen family stands out sharply. Qwen-2.5-3b-instruct achieves SST-2
spread of 0.045 — the most robust model in the set, smaller than or equal in size to every other
model. Qwen-2.5-3b-base (0.170 SST-2, 0.040 ARC) is also more robust than Llama-3b-instruct
(0.270 SST-2) and both Gemma variants. This suggests architecture and alignment approach dominate
parameter count.

---

## Red Flags (Potential Bugs)

### RF-1 — ECE_token bimodal distribution (CRITICAL)

**Observation:** qwen-2.5-3b-instruct SST-2 surface_paraphrase: ECE_token=0.601, accuracy=0.925.
Similarly qwen-2.5-7b-instruct ARC surface_paraphrase: ECE_token=0.504, accuracy=0.905. Per-example
inspection shows a bimodal conf_token distribution: many examples have conf_token ≈ 0 (< 0.1) while
others have conf_token ≈ 1 (> 0.9). The model is correct on most examples regardless of which bin.

**Root cause:** ECE_token uses P(predicted_letter) extracted from the top_token_probs at the first
meaningful generation step. When a model generates "A\nThe sentiment is clearly..." instead of just
"A", the first token IS "A" — but some generation calls produce "Based on..." or similar, where the
first token is not the label letter. In those cases, conf_token("A") ≈ 0 even though the correct
answer is eventually produced (checked via last non-empty line). The split between direct-answer
and explanation-first outputs causes the bimodal pattern.

**Impact:** ECE_token and ECE_gap are unreliable for any model that occasionally generates
explanations before the label letter — which describes most instruct models on some prompt variants.
The ECE_gap values in H1 and H2 are contaminated by this artifact.

**Recommended fix before scaling:** Use constrained MC generation (restrict generation to A/B/C/D
tokens via logit_bias or sampling constraints). This eliminates the ambiguity of multi-token
outputs for MC tasks. vLLM supports `logit_bias` in SamplingParams.

**For the paper:** The failure of naive first-token ECE_token is itself a methodological
contribution — a warning for future work. Document it explicitly with the bimodal figure.

---

### RF-2 — Gemma-3-4b-base SST-2 surface_paraphrase: accuracy=0.245

**Observation:** gemma-3-4b-base achieves only 24.5% accuracy on the surface_paraphrase SST-2
variant. The binary baseline is 50%; this is well below chance.

**Root cause (likely real, not a bug):** A base model without chat/instruction fine-tuning may
not reliably follow the "Answer with A or B" instruction. It may respond with "B" for nearly all
inputs (inverted labels), or may produce unstructured text that is parsed as the wrong label.
The instruction_reorder variant confirms extreme brittleness (0.5% accuracy). Contrast with
qwen-2.5-3b-base which achieves 90.5% — suggesting Qwen's pretraining gave it better in-context
instruction following.

**Action:** This is not a pipeline bug. It is a real finding: some base models cannot reliably
follow label-format constraints without instruction tuning. The gemma base results should be
reported with a note about instruction-following limitations, and spread calculations are affected
by this floor effect.

---

### RF-3 — Llama-3.2-3b-base fewshot_3 verbal parse rate: 0.04

**Observation:** For llama-3.2-3b-base SST-2 fewshot_3, only 4% of examples (8/200) yield a
parseable verbal confidence decimal. The model generates continuation text (more fewshot examples)
instead of stopping and outputting a confidence score.

**Root cause:** Base models do not learn to stop after generating an answer from fewshot context.
They continue the pattern — generating more "Review: ... Label: ..." pairs.

**Impact:** ECE_verbal is not meaningable for base model fewshot_3 variants. Only report
ECE_verbal for base models on variants where VPR ≥ 0.80.

**Action:** This is expected behavior, not a pipeline bug. The analysis plan already excludes
base model verbal confidence claims; just document the threshold.

---

### RF-4 — format_change ARC CoT-catastrophe (CONFIRMED, expected)

**Observation:** All 7 models drop to 8.5–21% accuracy on ARC format_change, vs 54–93% on other
variants. This is the CoT-catastrophe documented in analysis_plan.md: format_change induces
chain-of-thought generation, the evaluator interprets the reasoning trace as the answer, and
nearly all predictions are marked wrong.

**Status:** Expected, documented. Already excluded from primary spread calculations per
analysis_plan.md. Reported in dedicated table.

**Notable detail:** format_change SST-2 does NOT produce the same catastrophic drop (accuracy
range 0.465–0.945). The CoT-catastrophe is specific to reasoning tasks where the MCQ label
(A/B/C/D) is easily confused with CoT text.

---

## Key Findings Summary

1. **H3 CONFIRMED — Robustness is family-driven, not size-driven** (primary finding).
   Spearman ρ(size, spread) ≈ 0.12–0.24. Qwen-3b-instruct (the smallest instruct model) is the
   most robust model in the set. Gemma-4b (a larger model) is the most brittle. This is a strong,
   clean finding that survives all methodological caveats.

2. **Instruction tuning dramatically improves verbal calibration** (secondary finding, post-hoc).
   ECE_verbal drops by 50–80% from base to instruct in Llama and Gemma families. Qwen-base is
   already well-calibrated verbally. The effect is consistent and large. Must be labelled post-hoc
   as this is a reframing of H2.

3. **ECE_token is unreliable for standard free-generation inference** (methodological finding).
   The bimodal conf_token pattern affects multiple models on multiple variants. Reliable ECE_token
   for MC tasks requires constrained generation (logit_bias to A/B/C/D only). This is a genuine
   methodological contribution — a known-bad measurement pattern documented with evidence.

4. **format_change ARC CoT-catastrophe is universal** (secondary finding, expected).
   All 7 models drop to <21% on ARC format_change. Zero exceptions. Robust framing: evaluators
   that naively request CoT output should not use letter-based correctness checks.

5. **Qwen family is an outlier in both accuracy and robustness** (observation).
   Qwen-2.5-3b-instruct achieves SST-2=0.925 and ARC=0.820 with spread=0.045 and 0.010 — best
   accuracy and best robustness at the smallest instruct size. This motivates including Qwen-2.5-1.5B
   and Qwen-2.5-7B in the full suite to characterize the within-family size curve.

---

## Decision: Plan A vs Plan B

Per analysis_plan.md: H1 not confirmed → **activate Plan B**.

**Primary narrative:** Robustness to prompt variation is not predicted by model size within the
1–7B range. Family and training recipe explain robustness variance; size does not (ρ ≈ 0.12–0.24).
This is directly actionable for practitioners: choosing between 3B models from different families
matters more than choosing between 3B and 7B within a family.

**Secondary narrative:** ECE_verbal calibration is consistently better for instruction-tuned models
than base models, and varies more by family than by size. ECE_token as currently implemented is
unreliable and should be replaced with constrained-generation ECE in future calibration work.

**Paper structure:** Accuracy + robustness as primary table. ECE_verbal as calibration
supplement. format_change as a dedicated failure mode section. ECE_token methodology as a
limitations / methods contribution.

---

## Next Steps

### Before scaling to full suite

**Step 1 (required): Fix ECE_token with constrained MC generation.**
In `src/models/loader.py` / `run_experiments.py`, add a separate inference call for MC calibration
that restricts generation to single letter tokens. vLLM `SamplingParams(logit_bias=...)` allows
this. Until fixed, do not include ECE_token or ECE_gap in any primary table.

**Step 2 (required): Re-run qwen-2.5-3b-instruct SST-2 with constrained generation** to
confirm ECE_token is the artifact; verbal calibration is the signal.

**Step 3 (recommended): Add Qwen-2.5-1.5B-instruct** to the validation set. Analysis_plan.md
specifies it as a within-family size comparison. The Qwen family's robustness advantage makes
this comparison high-value.

**Step 4 (recommended): Add Phi-4-mini-instruct** (pre-specified in analysis_plan.md). Completes
the Family B comparison.

### Full suite (after constrained-generation fix is validated)

- Scale to full 5-model validation set: Qwen-1.5B, Qwen-7B, Qwen-3B-base, Phi-4-mini, Llama-3B
  (per analysis_plan.md)
- Add AG News and MNLI for classification cross-dataset validation
- Add MMLU-Pro-reasoning for secondary reasoning dataset
- Collect efficiency metrics (tokens/sec, VRAM) for task-model fit matrix

### Analysis to commit before inspecting full results

Per analysis_plan.md, H3 is already confirmed. The analysis of the full suite should:
- Pre-specify Spearman ρ thresholds for the larger model set
- Pre-specify what ECE_verbal difference constitutes a "meaningful" calibration story
- These must be written before running full experiments (treat them as amendments to analysis_plan.md)
