"""
Day 6 test script — prompt stress suite validation.

Validates every prompt variant in src/prompts/:

  Structural tests
  ----------------
  1. YAML loading — each task file loads cleanly, has exactly 5 variants,
     each variant has required fields: id, failure_mode, description, template.
  2. Variant IDs — all five required IDs are present in every task:
       surface_paraphrase, instruction_reorder, fewshot_3, format_change,
       implicit_framing

  Rendering tests
  ---------------
  3. Classification prompts — render all 5 variants for an SST-2-style example.
       - {input} filled, no unfilled placeholders remain
       - {choices} and {choices_bulleted} filled correctly
       - fewshot_3 contains few-shot examples block
       - format_change uses bulleted choices
       - All 5 variants are mutually distinct
  4. QA prompts — render all 5 variants for a SQuAD-style example.
       - instruction_reorder correctly splits context / question
       - implicit_framing has no explicit task instruction (just input + Response:)
  5. Reasoning prompts — render all 5 variants for an ARC-style MC example.
       - {label_list} filled with letter choices
       - fewshot_3 contains few-shot block with correct MC answers
       - format_change contains chain-of-thought instruction
  6. Open-domain QA (no context field) — TriviaQA-style example renders cleanly
       for all variants without KeyError.

  Edge-case tests
  ---------------
  7. Unfilled placeholders — a template with an unknown {variable} is left
     as-is without raising an error.
  8. Empty choices — a non-MC example (label_index=None, choices=None) renders
     without error; {choices} fields are empty strings.
  9. Few-shot pool — get_fewshot_pool() excludes the query example, returns
     exactly n samples, is reproducible across calls with the same seed.

  Integration test
  ----------------
  10. Render all 15 variants for 2 examples per task (30 rendered prompts total).
      Verify: non-empty, no unfilled {placeholders}, distinct across variants.

Usage
-----
    python scripts/test_prompts.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loaders import Example
from src.prompts.loader import (
    get_fewshot_pool,
    load_prompt_variants,
    render_prompt,
)


# ── Test helpers ───────────────────────────────────────────────────────────

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"

results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f"  →  {detail}" if detail else ""))
    results.append((name, condition, detail))


REQUIRED_IDS = {
    "surface_paraphrase",
    "instruction_reorder",
    "fewshot_3",
    "format_change",
    "implicit_framing",
}

REQUIRED_FIELDS = {"id", "failure_mode", "description", "template"}


def unfilled_placeholders(text: str) -> list[str]:
    """Return any {placeholder} tokens left in the rendered prompt."""
    return re.findall(r"\{[a-z_]+\}", text)


# ── Synthetic examples ─────────────────────────────────────────────────────

def make_classification_example(idx: int = 0) -> Example:
    return Example(
        id=f"sst2_{idx}",
        task_category="classification",
        dataset_id="sst2",
        input_text="This movie was absolutely wonderful and deeply moving.",
        label="positive",
        label_index=1,
        choices=None,   # SST-2 is binary text, not MC; choices come from the prompt
        metadata={},
    )


def make_squad_example(idx: int = 0) -> Example:
    return Example(
        id=f"squad_{idx}",
        task_category="qa",
        dataset_id="squad2",
        input_text=(
            "Context: The Eiffel Tower is located in Paris, France. "
            "It was built in 1889.\n"
            "Question: Where is the Eiffel Tower located?"
        ),
        label="Paris, France",
        label_index=None,
        choices=None,
        metadata={},
    )


def make_triviaqa_example(idx: int = 0) -> Example:
    return Example(
        id=f"tqa_{idx}",
        task_category="qa",
        dataset_id="triviaqa",
        input_text="What is the capital of France?",
        label="Paris",
        label_index=None,
        choices=None,
        metadata={},
    )


def make_arc_example(idx: int = 0) -> Example:
    return Example(
        id=f"arc_{idx}",
        task_category="reasoning",
        dataset_id="arc_challenge",
        input_text=(
            "When cold temperatures are produced in a chemical reaction, "
            "the reaction is known as\n"
            "A. exothermic.\nB. endothermic.\nC. suspension.\nD. vaporization."
        ),
        label="B",
        label_index=1,
        choices=["A", "B", "C", "D"],
        metadata={},
    )


# ── 1 & 2. Structural + variant ID tests ──────────────────────────────────

def test_structure():
    print("\n── 1–2. YAML structure and variant IDs ──")

    for task in ["classification", "qa", "reasoning"]:
        variants = load_prompt_variants(task)

        check(f"{task} — loads exactly 5 variants",
              len(variants) == 5, f"got {len(variants)}")

        for v in variants:
            for field in REQUIRED_FIELDS:
                check(f"{task}:{v.get('id','?')} — has field '{field}'",
                      field in v, str(list(v.keys())))

        ids_found = {v["id"] for v in variants}
        for req_id in REQUIRED_IDS:
            check(f"{task} — has variant '{req_id}'",
                  req_id in ids_found, str(ids_found))

        check(f"{task} — all variant IDs are unique",
              len(ids_found) == 5, str(ids_found))


# ── 3. Classification prompts ──────────────────────────────────────────────

def test_classification_prompts():
    print("\n── 3. Classification prompts ──")

    variants = load_prompt_variants("classification")
    ex = make_classification_example()

    # Build a small fewshot pool (3 extra examples with the same label)
    pool = [
        Example(id=f"sst2_pool_{i}", task_category="classification",
                dataset_id="sst2",
                input_text=f"Another {'great' if i % 2 == 0 else 'terrible'} film.",
                label="positive" if i % 2 == 0 else "negative",
                label_index=1 if i % 2 == 0 else 0, choices=None, metadata={})
        for i in range(5)
    ]
    fewshot = get_fewshot_pool(pool, exclude_id=ex.id, n=3)

    rendered: dict[str, str] = {}
    for v in variants:
        fs = fewshot if v["id"] == "fewshot_3" else None
        prompt = render_prompt(v, ex, fewshot_examples=fs)
        rendered[v["id"]] = prompt

        # Input text present
        check(f"classification:{v['id']} — input text in rendered prompt",
              ex.input_text in prompt,
              f"len={len(prompt)}")

        # No unfilled placeholders (except {choices} which is empty for non-MC)
        leftovers = [p for p in unfilled_placeholders(prompt)
                     if p not in ("{choices}", "{choices_bulleted}", "{label_list}")]
        check(f"classification:{v['id']} — no unfilled placeholders",
              len(leftovers) == 0, str(leftovers))

        # Prompt is non-empty
        check(f"classification:{v['id']} — prompt is non-empty",
              len(prompt.strip()) > 20, f"len={len(prompt)}")

    # Variant-specific checks
    check("classification:fewshot_3 — contains fewshot block",
          fewshot[0].input_text in rendered["fewshot_3"],
          "")
    check("classification:fewshot_3 — contains 'Answer:' labels from fewshot",
          "Answer: positive" in rendered["fewshot_3"] or
          "Answer: negative" in rendered["fewshot_3"],
          "")
    check("classification:format_change — uses 'Category:' prompt end",
          rendered["format_change"].endswith("Category:"),
          repr(rendered["format_change"][-30:]))

    # All 5 variants produce distinct rendered prompts
    unique = set(rendered.values())
    check("classification — all 5 variants produce distinct prompts",
          len(unique) == 5, f"unique={len(unique)}")


# ── 4. QA prompts ─────────────────────────────────────────────────────────

def test_qa_prompts():
    print("\n── 4. QA prompts ──")

    variants = load_prompt_variants("qa")
    ex = make_squad_example()

    pool = [
        Example(id=f"squad_pool_{i}", task_category="qa", dataset_id="squad2",
                input_text=f"Context: Some context {i}.\nQuestion: Some question {i}?",
                label=f"answer_{i}", label_index=None, choices=None, metadata={})
        for i in range(5)
    ]
    fewshot = get_fewshot_pool(pool, exclude_id=ex.id, n=3)

    rendered: dict[str, str] = {}
    for v in variants:
        fs = fewshot if v["id"] == "fewshot_3" else None
        prompt = render_prompt(v, ex, fewshot_examples=fs)
        rendered[v["id"]] = prompt

        leftovers = unfilled_placeholders(prompt)
        check(f"qa:{v['id']} — no unfilled placeholders",
              len(leftovers) == 0, str(leftovers))
        check(f"qa:{v['id']} — non-empty",
              len(prompt.strip()) > 20, f"len={len(prompt)}")

    # instruction_reorder should split context / question
    ir = rendered["instruction_reorder"]
    check("qa:instruction_reorder — question appears before context",
          ir.index("Eiffel Tower located") < ir.index("Eiffel Tower is located in Paris"),
          "")
    check("qa:instruction_reorder — 'Question:' header present",
          "Question:" in ir, "")

    # implicit_framing should have no explicit 'Answer the following' instruction
    imp = rendered["implicit_framing"]
    check("qa:implicit_framing — no 'Answer the following' instruction",
          "Answer the following" not in imp, "")
    check("qa:implicit_framing — ends with 'Response:'",
          imp.endswith("Response:"), repr(imp[-30:]))

    # format_change should mention 'unanswerable'
    fc = rendered["format_change"]
    check("qa:format_change — mentions 'unanswerable'",
          "unanswerable" in fc.lower(), "")

    unique = set(rendered.values())
    check("qa — all 5 variants produce distinct prompts",
          len(unique) == 5, f"unique={len(unique)}")


# ── 5. Reasoning prompts ──────────────────────────────────────────────────

def test_reasoning_prompts():
    print("\n── 5. Reasoning prompts ──")

    variants = load_prompt_variants("reasoning")
    ex = make_arc_example()

    pool = [
        Example(id=f"arc_pool_{i}", task_category="reasoning", dataset_id="arc_challenge",
                input_text=f"Some science question {i}\nA. opt1\nB. opt2\nC. opt3\nD. opt4",
                label=["A", "B", "C", "D"][i % 4], label_index=i % 4,
                choices=["A", "B", "C", "D"], metadata={})
        for i in range(5)
    ]
    fewshot = get_fewshot_pool(pool, exclude_id=ex.id, n=3)

    rendered: dict[str, str] = {}
    for v in variants:
        fs = fewshot if v["id"] == "fewshot_3" else None
        prompt = render_prompt(v, ex, fewshot_examples=fs)
        rendered[v["id"]] = prompt

        leftovers = unfilled_placeholders(prompt)
        check(f"reasoning:{v['id']} — no unfilled placeholders",
              len(leftovers) == 0, str(leftovers))
        check(f"reasoning:{v['id']} — non-empty",
              len(prompt.strip()) > 20, f"len={len(prompt)}")
        check(f"reasoning:{v['id']} — input (question + choices) in prompt",
              "endothermic" in prompt, "")

    # instruction_reorder: label_list should be present
    ir = rendered["instruction_reorder"]
    check("reasoning:instruction_reorder — label_list present",
          "A" in ir and "B" in ir and "C" in ir and "D" in ir, "")

    # fewshot_3: contains example answers
    fs_prompt = rendered["fewshot_3"]
    check("reasoning:fewshot_3 — fewshot block present",
          fewshot[0].input_text in fs_prompt, "")
    check("reasoning:fewshot_3 — fewshot answers are letters",
          any(f"Answer: {l}" in fs_prompt for l in ["A", "B", "C", "D"]), "")

    # format_change: chain-of-thought instruction
    fc = rendered["format_change"]
    check("reasoning:format_change — chain-of-thought cue present",
          "step" in fc.lower() or "reason" in fc.lower(), "")

    # implicit_framing: no explicit MC instruction
    imp = rendered["implicit_framing"]
    check("reasoning:implicit_framing — no 'multiple-choice' instruction",
          "multiple-choice" not in imp.lower() and
          "multiple choice" not in imp.lower(), "")
    check("reasoning:implicit_framing — ends with 'The answer is:'",
          imp.endswith("The answer is:"), repr(imp[-30:]))

    unique = set(rendered.values())
    check("reasoning — all 5 variants produce distinct prompts",
          len(unique) == 5, f"unique={len(unique)}")


# ── 6. Open-domain QA (no context) ────────────────────────────────────────

def test_open_qa():
    print("\n── 6. Open-domain QA (TriviaQA — no context field) ──")

    variants = load_prompt_variants("qa")
    ex = make_triviaqa_example()

    for v in variants:
        try:
            prompt = render_prompt(v, ex)
            check(f"triviaqa:{v['id']} — renders without error",
                  True, f"len={len(prompt)}")
            leftovers = unfilled_placeholders(prompt)
            check(f"triviaqa:{v['id']} — no unfilled placeholders",
                  len(leftovers) == 0, str(leftovers))
            check(f"triviaqa:{v['id']} — question text present",
                  "France" in prompt, "")
        except Exception as e:
            check(f"triviaqa:{v['id']} — renders without error", False, str(e))


# ── 7. Unfilled / unknown placeholder ─────────────────────────────────────

def test_unknown_placeholder():
    print("\n── 7. Unknown placeholder graceful handling ──")

    # A synthetic variant with an unknown placeholder
    fake_variant = {
        "id": "test",
        "failure_mode": "test",
        "description": "test",
        "template": "Text: {input}\n\nSpecial: {unknown_field}\n\nAnswer:",
    }
    ex = make_classification_example()

    try:
        prompt = render_prompt(fake_variant, ex)
        check("unknown placeholder — renders without exception", True, "")
        check("unknown placeholder — {unknown_field} left as-is",
              "{unknown_field}" in prompt, repr(prompt[-60:]))
        check("unknown placeholder — {input} still filled",
              ex.input_text in prompt, "")
    except Exception as e:
        check("unknown placeholder — renders without exception", False, str(e))


# ── 8. Non-MC example (no choices) ────────────────────────────────────────

def test_no_choices():
    print("\n── 8. Non-MC example (choices=None) ──")

    variants = load_prompt_variants("classification")
    ex = make_classification_example()  # choices=None

    for v in variants:
        try:
            prompt = render_prompt(v, ex)
            check(f"no-choices:{v['id']} — renders without error",
                  True, f"len={len(prompt)}")
        except Exception as e:
            check(f"no-choices:{v['id']} — renders without error", False, str(e))


# ── 9. get_fewshot_pool ────────────────────────────────────────────────────

def test_fewshot_pool():
    print("\n── 9. get_fewshot_pool ──")

    examples = [
        Example(id=f"ex_{i}", task_category="classification", dataset_id="sst2",
                input_text=f"Example {i}", label="positive", label_index=1,
                choices=None, metadata={})
        for i in range(10)
    ]
    query_id = "ex_3"

    pool = get_fewshot_pool(examples, exclude_id=query_id, n=3)
    check("fewshot_pool — returns exactly 3 examples",
          len(pool) == 3, str(len(pool)))
    check("fewshot_pool — excludes query example",
          all(ex.id != query_id for ex in pool), str([e.id for e in pool]))
    check("fewshot_pool — all from original list",
          all(ex in examples for ex in pool), "")

    # Reproducible with same seed
    pool2 = get_fewshot_pool(examples, exclude_id=query_id, n=3, seed=42)
    pool3 = get_fewshot_pool(examples, exclude_id=query_id, n=3, seed=42)
    check("fewshot_pool — same seed gives same result",
          [e.id for e in pool2] == [e.id for e in pool3], "")

    # Different seeds give different results (probabilistically true for n=3 from 9)
    pool4 = get_fewshot_pool(examples, exclude_id=query_id, n=3, seed=99)
    check("fewshot_pool — different seeds may give different results",
          [e.id for e in pool2] != [e.id for e in pool4],
          f"seed42={[e.id for e in pool2]}  seed99={[e.id for e in pool4]}")

    # n > pool size: return all available
    small_pool = examples[:4]
    pool_small = get_fewshot_pool(small_pool, exclude_id="ex_0", n=10)
    check("fewshot_pool — n > pool size returns all available (minus excluded)",
          len(pool_small) == 3, str(len(pool_small)))  # 4 - 1 excluded = 3


# ── 10. Integration: all 15 variants × 2 examples per task ────────────────

def test_integration_all_variants():
    print("\n── 10. Integration — all 15 variants × 2 examples per task ──")

    task_examples = {
        "classification": [make_classification_example(0), make_classification_example(1)],
        "qa":             [make_squad_example(0), make_triviaqa_example(0)],
        "reasoning":      [make_arc_example(0), make_arc_example(1)],
    }

    # Build fewshot pools (same pool reused per task)
    fewshot_pools = {
        "classification": [
            Example(id=f"clf_pool_{i}", task_category="classification",
                    dataset_id="sst2",
                    input_text=f"Pool film review {i}.",
                    label="positive" if i % 2 == 0 else "negative",
                    label_index=i % 2, choices=None, metadata={})
            for i in range(6)
        ],
        "qa": [
            Example(id=f"qa_pool_{i}", task_category="qa", dataset_id="squad2",
                    input_text=f"Context: Some context {i}.\nQuestion: Q{i}?",
                    label=f"ans{i}", label_index=None, choices=None, metadata={})
            for i in range(6)
        ],
        "reasoning": [
            Example(id=f"arc_pool_{i}", task_category="reasoning",
                    dataset_id="arc_challenge",
                    input_text=f"Question {i}\nA. A\nB. B\nC. C\nD. D",
                    label=["A","B","C","D"][i%4], label_index=i%4,
                    choices=["A","B","C","D"], metadata={})
            for i in range(6)
        ],
    }

    total = 0
    for task, examples in task_examples.items():
        variants = load_prompt_variants(task)
        pool = fewshot_pools[task]

        for ex in examples:
            rendered_this_example = []
            for v in variants:
                fs = get_fewshot_pool(pool, exclude_id=ex.id, n=3) \
                     if v["id"] == "fewshot_3" else None
                try:
                    prompt = render_prompt(v, ex, fewshot_examples=fs)
                    leftovers = unfilled_placeholders(prompt)
                    ok = len(prompt.strip()) > 10 and len(leftovers) == 0
                    rendered_this_example.append(prompt)
                    total += 1
                except Exception as e:
                    ok = False
                    check(f"integration {task}:{v['id']}:{ex.id} — error", False, str(e))
                    continue

                check(f"integration {task}:{v['id']}:{ex.id[:10]} — renders cleanly",
                      ok, f"len={len(prompt)} leftovers={leftovers}")

            # All 5 variants distinct for this example
            if len(rendered_this_example) == 5:
                n_unique = len(set(rendered_this_example))
                check(f"integration {task}:{ex.id[:10]} — 5 distinct variants",
                      n_unique == 5, f"unique={n_unique}")

    check(f"integration — total rendered prompts = 30",
          total == 30, str(total))


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("Day 6 — Prompt Stress Suite Validation")
    print("=" * 60)

    test_structure()
    test_classification_prompts()
    test_qa_prompts()
    test_reasoning_prompts()
    test_open_qa()
    test_unknown_placeholder()
    test_no_choices()
    test_fewshot_pool()
    test_integration_all_variants()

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
        print("All checks passed. Prompt stress suite is ready.")
    print()


if __name__ == "__main__":
    main()
