"""
Prompt template loader and renderer.

Prompt templates are defined in YAML files under src/prompts/:
    classification_prompts.yaml
    qa_prompts.yaml
    reasoning_prompts.yaml

Each YAML file contains 5 variants. Each variant has:
    id           — short identifier used in result files (e.g. "surface_paraphrase")
    failure_mode — the production scenario this variant stress-tests
    template     — the prompt string with {placeholder} fields

Placeholder fields filled by render_prompt():
    {input}            — full input text from the Example
    {context}          — context portion of QA input (split on "Question:")
    {question}         — question portion of QA input
    {choices}          — comma-separated choice labels (e.g. "A, B, C, D")
    {choices_bulleted} — newline-separated "- A" style list
    {label_list}       — same as {choices}, used in reasoning templates
    {fewshot_examples} — rendered few-shot block (empty string if not a few-shot variant)

Unknown placeholders are left as-is (no KeyError), so templates with fields not
relevant to a given example type degrade gracefully.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from src.data.loaders import Example

PROMPT_DIR = Path(__file__).parent

TASK_TO_FILE = {
    "classification": "classification_prompts.yaml",
    "qa": "qa_prompts.yaml",
    "reasoning": "reasoning_prompts.yaml",
}


def load_prompt_variants(task: str) -> list[dict]:
    path = PROMPT_DIR / TASK_TO_FILE[task]
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["variants"]


def render_prompt(
    variant: dict,
    example: Example,
    fewshot_examples: list[Example] | None = None,
) -> str:
    template = variant["template"]
    ctx: dict = {}

    # ── input / context / question fields ──────────────────────────────────
    ctx["input"] = example.input_text

    # For QA instruction_reorder variant that splits context and question
    if "\nQuestion:" in example.input_text:
        parts = example.input_text.split("\nQuestion:", 1)
        ctx["context"] = parts[0].replace("Context:", "").strip()
        ctx["question"] = parts[1].strip()
    else:
        ctx["context"] = example.input_text
        ctx["question"] = example.input_text

    # ── choices fields ──────────────────────────────────────────────────────
    if example.choices:
        ctx["choices"] = ", ".join(example.choices)
        ctx["choices_bulleted"] = "\n".join(f"- {c}" for c in example.choices)
        ctx["label_list"] = ", ".join(example.choices)
    else:
        ctx["choices"] = ""
        ctx["choices_bulleted"] = ""
        ctx["label_list"] = ""

    # ── few-shot examples ───────────────────────────────────────────────────
    if fewshot_examples:
        shots = []
        for ex in fewshot_examples:
            shots.append(f"{ex.input_text}\nAnswer: {ex.label}")
        ctx["fewshot_examples"] = "\n\n".join(shots)
    else:
        ctx["fewshot_examples"] = ""

    # Fill template — only replace keys that exist in the template
    prompt = template
    for key, value in ctx.items():
        prompt = prompt.replace("{" + key + "}", value)

    return prompt.strip()


def get_fewshot_pool(
    examples: list[Example],
    exclude_id: str,
    n: int = 3,
    seed: int = 42,
) -> list[Example]:
    """Sample n few-shot examples from the pool, excluding the current example."""
    pool = [ex for ex in examples if ex.id != exclude_id]
    rng = random.Random(seed)
    return rng.sample(pool, min(n, len(pool)))
