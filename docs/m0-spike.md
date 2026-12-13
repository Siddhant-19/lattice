# M0 spike: is Laya good enough on real data?

The PRD's first milestone is a go/no-go check before relying on Lattice for real decisions.

**Status: not run yet.** It needs the real model, which downloads from huggingface.co. The
environment that built v0.1.0 had no access to that host, so every test there used the fake
backend. Run the spike on a machine with internet access and paste the results below.

## What it measures

- **Accuracy per question** against ~200 labelled rows, after a temperature fit: accepted accuracy
  and coverage at the chosen threshold.
- **Latency on a laptop CPU:** model load time, `tag()` on one text, batched seconds per row, and
  the projected time for 5,000 rows.
- **Go/no-go:** GO if at least half the questions reach ≥ 85% accepted accuracy at ≥ 60% coverage.

## How to run it

Use your own data if you can (≈200 rows labelled by you or by Claude via `lattice teacher-sample`).
The shipped examples work too, but their texts are synthetic and easier than real feedback.

```bash
pip install -e ".[laya]"
python spike/m0_spike.py examples/feedback/feedback.csv examples/feedback/feedback-v1.yaml \
  --labels examples/feedback/teacher_labels.jsonl --text-col feedback --id-col ticket_id \
  --device cpu --out docs/m0-results-feedback.md
```

To compare yes/no option wordings (one of the open M0 questions), rerun with, for example:

```bash
python spike/m0_spike.py ... --yes-desc "Applies: the text says this." \
  --no-desc "Does not apply: the text does not say this." --out docs/m0-results-wording-b.md
```

## Decisions M0 settles

| Question | Default in v0.1.0 | Change if the spike shows |
| --- | --- | --- |
| yes/no option descriptions | `Yes: the text clearly says or shows this.` / `No: the text does not say or show this, or it is not mentioned.` | another wording is clearly better across questions |
| Context field format | `Field: value` lines, then `Text: ...` | answers get worse with context fields |
| CPU throughput | 0.2–0.5 s/row for 10 questions (from Laya's reported figures) | measured numbers differ: update README and `lint.estimate_runtime` |
| Teacher sample size | 100 rows, oversampling predicted "yes" | rare attributes still have < 10 positives |

## Results

_Paste the generated Markdown here._
