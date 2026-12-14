# M0 spike: is Laya good enough on real data?

The PRD's first milestone is a go/no-go check before relying on Lattice for real decisions.

**Status: not run yet.** It needs the real model, which downloads from huggingface.co. The
environment that built v0.1.0 had no access to that host, so every test there used the fake
backend. Run the spike on a machine with internet access and paste the results below.

## What it measures

- **Accuracy per question** against ~200 labelled rows, after a temperature fit: accepted accuracy
  and coverage at the chosen threshold.
- **Latency on a CPU:** model load time, `tag()` on one text, batched seconds per row, and
  the projected time for 5,000 rows.
- **Go/no-go:** GO if at least half the questions reach ≥ 85% accepted accuracy at ≥ 60% coverage
  and balanced accuracy ≥ 0.75. (The PRD's rule had no balanced-accuracy part; see Results for why
  it was added.)

## How to run it

Use your own data if you can (≈200 rows labelled by you or by Claude via `lattice teacher-sample`).
The shipped examples work too, but their texts are synthetic and easier than real feedback.

```bash
pip install -e ".[laya]"
python spike/m0_spike.py examples/feedback/feedback.csv examples/feedback/feedback-v1.yaml \
  --labels examples/feedback/teacher_labels.jsonl --text-col feedback --id-col ticket_id \
  --device cpu --out docs/m0-results-feedback.md
```

To compare yes/no encodings (raw accuracy and macro-F1, no calibration) on the first N labelled rows:

```bash
python spike/compare_yes_no_encodings.py feedback feedback ticket_id 60
python spike/compare_yes_no_encodings.py reviews review_text review_id 60
```

## Decisions M0 settles

| Question | Default in v0.1.0 | Change if the spike shows |
| --- | --- | --- |
| yes/no encoding | **Settled:** keys `true` / `false`; `true` = the question's statement, `false` = `The text does not say this.` | — |
| Context field format | `Field: value` lines, then `Text: ...` | answers get worse with context fields |
| CPU throughput | **Measured:** about 1.0–1.3 s per text for 8 questions on 4 CPU cores | — (README and `lint.estimate_runtime` updated) |
| Teacher sample size | 100 rows, oversampling predicted "yes" | rare attributes still have < 10 positives |

## Results (v0.1.0, 2026-12)

Run on the shipped synthetic examples (120 teacher-labelled rows each), English Laya checkpoint,
4-core cloud CPU, no GPU. Full outputs: [m0/feedback.md](m0/feedback.md),
[m0/reviews.md](m0/reviews.md) (and the `.json` next to them).

**Verdict: NO-GO for zero-shot Laya on these specs.** 3 of 8 feedback questions and 1 of 8 review
questions are trusted. Lattice itself works end to end; the gap is base-model accuracy. Next step is
fine-tuning (M4) on a GPU, and running M0 again on real data.

### 1. yes/no encoding

Raw accuracy / mean macro-F1 over the yes/no questions, first 60 labelled rows, threshold 0.5:

| Variant | Encoding | Feedback | Reviews |
| --- | --- | --- | --- |
| A | keys `yes`/`no`, generic descriptions (the v0.1.0 draft) | .731 / .654 | .714 / .597 |
| B | `yes` = the statement, instructions "Is this statement true…" | .820 / .658 | .760 / .600 |
| C | `True: <statement>` / `False: …` descriptions | .704 / .625 | .750 / .630 |
| D | keys `true`/`false`, generic descriptions | .756 / .642 | .806 / .680 |
| E | `noul` question type | .759 / .629 | .799 / .639 |
| F | keys `true`/`false`, statement as `true`, "Is this statement true…" prefix | .841 / .701 | .823 / .542 |
| **G** | **keys `true`/`false`, statement as `true`, question as instructions** | .759 / .652 | .841 / .670 |

G was picked: best accuracy on reviews, F1 close to the best on both, and no prefix wording to tune.
F is close; its reviews F1 dropped because it said "false" to almost everything there. The gaps are
small on 60 rows, so treat this as a sensible default rather than a proven winner.

### 2. Accuracy after calibration

| Spec | trusted | weak | failing | Trusted questions |
| --- | --- | --- | --- | --- |
| feedback-v1 | 3 | 2 | 3 | is_bug, mentions_multiple_customers, single_order_incident |
| reviews-v1 | 1 | 3 | 4 | would_recommend |

Patterns:

- **Rare "yes" questions mostly fail.** For mentions_competitor, mentions_packaging and
  mentions_repeat_purchase, Laya says "no" nearly every time, so accuracy is 0.82–0.91 but
  balanced accuracy is about 0.5, which is chance.
- **Scale and multi-option questions are weak.** `urgency` (scale) is at 23% accuracy;
  `main_topic` (choice) only reaches 82% when accepting 23% of rows.
- **Temperature fitting helped calibration but not ranking.** ECE fell for most questions; it
  cannot fix a question whose probabilities do not separate the classes.

### 3. Why balanced accuracy was added to the status rule

With the PRD's rule (accepted accuracy ≥ 90% at ≥ 60% coverage for trusted, ≥ 85% for M0 GO),
the first run read **GO** on both specs (6/8 and 7/8). That result was wrong: most of the
"passing" questions were rare-yes questions that always answered "no". On the synthetic data 85–90%
of rows are "no", so always saying "no" already clears the accuracy bar.

The status rule now also needs **balanced accuracy** (the mean, over answers, of the share of
accepted rows with that true answer that Lattice gets right; an answer with no accepted rows counts
as 0): ≥ 0.75 for trusted, ≥ 0.60 for weak (`--target-balanced` to change). The rerun gives the
table above.

### 4. Speed (CPU)

| | feedback-v1 | reviews-v1 |
| --- | --- | --- |
| Model load | 6.3 s | 5.7 s |
| `tag()` one text, median | 1.07 s | 1.09 s |
| Batched, per row | 1.05 s | 1.25 s |
| 5,000 rows | ≈ 87 min | ≈ 104 min |

8 questions each, 4 cores. That is roughly 0.13–0.16 s per question per row. The PRD target of
20–40 minutes for 5,000 rows on a laptop is **not** met on this CPU; a GPU is needed for it
(Laya reports about 160 ms per text on a T4). A faster laptop CPU may do better than this cloud
CPU, but likely not 3×.

### 5. Other findings

- Laya 0.6.0 warns at load that the English checkpoint "ships invalid temperatures" and that its
  confidence is uncalibrated. Lattice fits its own temperature per question, so this is expected.
- Results are deterministic: two runs on the same 50 rows gave identical outputs (smoke test).
- Context fields (`Rating: 4` lines above the text) were used throughout; they were not compared
  against text-only in this spike.

### Recommendations

1. **Fine-tune (M4) on a GPU.** `lattice finetune-export` then `lattice finetune`; Kaggle or Colab
   GPUs work. Use more labels than the 120 here, with at least 20–30 "yes" rows per rare question.
   (Not attempted in M0: CPU fine-tuning would take hours, and the synthetic examples are too
   templated to give a fair holdout.)
2. **Run M0 again on real feedback.** The synthetic examples are templated, which may make them
   easier or harder than real text. Real data decides go/no-go.
3. **Until then, ship only trusted questions.** `lattice run` already refuses failing questions;
   weak ones go to review.
