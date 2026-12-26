"""Question framing: use-case templates, and prompts any LLM can use to draft specs or label data.

The library itself never calls an LLM. It writes prompts; you (or Claude Code, or a chat model)
paste them into an LLM and bring the result back as a spec YAML or a labels JSONL file.
"""

from __future__ import annotations

import json
from importlib import resources
from string import Template
from typing import Any

from lattice.data import Profile
from lattice.spec import Spec

USE_CASES = ("feedback", "reviews", "custom")

RULES_MD = """\
1. **One fact per question.** No "and/or". Split "is this a bug or a missing feature" into two questions.
2. **Observable, not inferential.** Ask what the text shows, not what it implies. "Does this apply to a
   wider set of customers?" is an inference; decompose it into signals the text can show
   (`mentions_multiple_customers`, `describes_product_wide_behaviour`, `single_order_incident`) and
   combine them with a `derived` rule.
3. **Write yes/no questions as a statement to verify**: "The review complains about the size or fit of
   the product.", not "Is there a sizing problem?"
4. **Self-explanatory option keys.** The model reads keys more than descriptions: `sizing_issue`, not `q4`.
5. **Always give an escape option** (`other`, `not_mentioned`) for choice questions.
6. **Keep options few** (8 or fewer). Prefer several yes/no questions over one long choice.
7. **Short wording.** Question + options must fit ~192 tokens (English) / ~256 (multilingual).
8. **Ground in the sample.** Only propose attributes that at least a few sample rows support.
9. **5-15 attributes per spec.** More costs latency and review effort.
"""

SPEC_SCHEMA_MD = """\
```yaml
spec: <name>-v1                # name + version; bump it when you change questions
language: auto                 # auto | en | multilingual (Hindi/Hinglish and 100+ languages)
review_threshold: 0.70         # default confidence bar; calibrate sets one per question
context_fields: []             # extra columns shown to the model, e.g. [rating, product_name]
long_text: truncate            # truncate | long_context | chunk
attributes:
  - id: snake_case_id
    type: yes_no               # yes_no | choice | scale
    question: "A statement the text can confirm."
    hint: "Optional: what counts as yes / no."
  - id: request_type
    type: choice
    question: "What is the text mainly asking for?"
    options: {bug_fix: "Fix something broken", new_feature: "Add something new", other: "None of the above"}
  - id: urgency
    type: scale
    question: "How urgent is this?"
    levels: [low, medium, high, critical]
derived:                       # optional rules over other attributes
  - id: likely_systemic
    rule: "mentions_multiple_customers == 'yes' and single_order_incident == 'no'"
```
"""

_FRAME_PROMPT = Template("""\
# Draft a Lattice attribute spec

You are helping design the questions that Lattice will ask about every row of a text dataset.
Lattice runs a small local model (Laya, a ~400M-parameter encoder) that reads each text once and
answers typed questions. It is good at "is this observable in the text?" and bad at inference that
needs world knowledge, so the wording of each question matters more than anything else.

## The use case

$use_case

## The data

$profile

### Sample rows

```jsonl
$sample
```

## Rules for good questions

$rules
## Spec format

$schema
## Starting point

This starter spec came from Lattice's `$template` template. Keep what fits the use case and the
sample, drop what does not, and add what is missing:

```yaml
$spec_yaml```

## Your task

Return ONLY the improved spec as YAML (no commentary), with 5-15 attributes that follow every rule
above and are supported by the sample rows. Then the user will run `lattice validate` on it.
""")

_LABEL_PROMPT = Template("""\
# Label texts for Lattice calibration

You are the teacher. For each text below, answer every question exactly as defined. Your answers
are used to measure how accurate a small model is on each question, so be careful and literal:
answer from what the text says, not from what might be true.

## Questions

$questions

## Output format

Return one JSON object per line (JSONL), one line per text, nothing else:

```jsonl
$example
```

Use exactly the allowed values shown for each question. Use "unsure" only when the text truly
cannot be judged; those labels are skipped.

## Texts

```jsonl
$rows
```
""")


def template_spec(use_case: str) -> Spec:
    if use_case not in USE_CASES:
        raise ValueError(f"unknown use case {use_case!r}; choose one of {USE_CASES}")
    text = resources.files("lattice.frame").joinpath("templates", f"{use_case}.yaml").read_text(encoding="utf-8")
    return Spec.from_yaml(text)


def _profile_md(profile: Profile | None) -> str:
    if profile is None:
        return "(No data profile was given. Run `lattice frame --data <file>` to include one.)"
    langs = ", ".join(f"{k} {v:.0%}" for k, v in profile.languages.items()) or "n/a"
    lines = [
        f"- Rows: {profile.rows} (empty: {profile.empty_texts}, exact duplicates: {profile.duplicate_texts})",
        f"- Length (est. tokens): median {profile.tokens['p50']:.0f}, p90 {profile.tokens['p90']:.0f}, "
        f"max {profile.tokens['max']:.0f}",
        f"- Languages: {langs} -> recommended `language: {profile.recommended_language}`",
        f"- Recommended `long_text: {profile.recommended_long_text}`",
    ]
    lines += [f"- Note: {n}" for n in profile.notes]
    return "\n".join(lines)


def frame_prompt(use_case_text: str, spec: Spec, profile: Profile | None = None, template: str = "custom") -> str:
    sample = "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in (profile.sample if profile else []))
    return _FRAME_PROMPT.substitute(
        use_case=use_case_text.strip() or "(Describe what you want to learn from the texts.)",
        profile=_profile_md(profile),
        sample=sample or "(no sample)",
        rules=RULES_MD,
        schema=SPEC_SCHEMA_MD,
        template=template,
        spec_yaml=spec.to_yaml(),
    )


def _question_md(spec: Spec) -> str:
    out = []
    for a in spec.attributes:
        allowed = " | ".join(f'"{v}"' for v in a.values)
        out.append(f"### `{a.id}` ({a.type})\n\n{a.question}\n")
        if a.hint:
            out.append(f"Hint: {a.hint}\n")
        if a.type == "choice":
            out.append("\n".join(f"- `{k}`: {v}" for k, v in (a.options or {}).items()) + "\n")
        if a.type == "scale":
            out.append("Levels, low to high: " + ", ".join(f"`{x}`" for x in a.levels or []) + "\n")
        for ex in a.examples:
            out.append(f'Example: "{ex.text}" -> "{ex.answer}"\n')
        out.append(f"Allowed values: {allowed}\n")
    return "\n".join(out)


def label_prompt(spec: Spec, rows: list[dict[str, Any]]) -> str:
    example = json.dumps({"id": rows[0]["id"] if rows else "1", "labels": {a.id: a.values[0] for a in spec.attributes}},
                         ensure_ascii=False)
    return _LABEL_PROMPT.substitute(
        questions=_question_md(spec),
        example=example,
        rows="\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows),
    )
