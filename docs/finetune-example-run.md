# Fine-tuning example run (feedback, 2026-12)

The first full run of `notebooks/finetune_gpu.ipynb`, on the shipped `feedback` example, with the
notebook's default settings. **It shows the pipeline works. It does not show how much fine-tuning
helps on real feedback:** the example's holdout is made of sentences the model was trained on.

## Setup

| | |
| --- | --- |
| Base model | `convaiinnovations/laya` (English) |
| Graded rows (holdout) | the 120-row teacher sample, `examples/feedback/teacher_labels.jsonl` |
| Training rows | the other 180 labelled rows, minus those whose text and context matched a graded row: 128 rows, 922 items (one per question) |
| Settings | 4 epochs, micro-batch 8, grad-accum 2 (232 optimizer updates) |
| Hardware | 4-core CPU, no GPU: this session had none. Colab or Kaggle was not reachable from it. |
| Time | 60 min end to end: baseline calibration 4 min, fine-tune 52 min, recalibration 3 min |

## Results

Laya's own before/after check on the 960 held-out items (120 rows × 8 questions):

| metric | before | after |
| --- | --- | --- |
| accuracy | 0.757 | 0.999 |
| loss | 0.495 | 0.024 |
| ECE | 0.087 | 0.001 |

Lattice calibration on the same 120 rows: **3 of 8 questions trusted before, 8 of 8 after**, none worse.

| question | before | after | acc@τ before → after | balanced before → after |
| --- | --- | --- | --- | --- |
| is_bug | trusted | trusted | 0.90 → 1.00 | 0.90 → 1.00 |
| is_feature_request | failing | trusted | 0.79 → 1.00 | 0.62 → 1.00 |
| mentions_multiple_customers | trusted | trusted | 0.92 → 1.00 | 0.95 → 1.00 |
| describes_product_wide_behaviour | weak | trusted | 0.84 → 1.00 | 0.92 → 1.00 |
| single_order_incident | trusted | trusted | 0.90 → 1.00 | 0.76 → 1.00 |
| mentions_competitor | failing | trusted | 0.91 → 0.99 | 0.54 → 1.00 |
| churn_risk_language | weak | trusted | 0.92 → 1.00 | 0.61 → 1.00 |
| urgency (scale) | failing | trusted | 0.22 → 1.00 | 0.18 → 1.00 |

Raw files: [comparison.csv](finetune-example/comparison.csv),
[calibration-base.json](finetune-example/calibration-base.json),
[calibration-ft.json](finetune-example/calibration-ft.json),
[laya_train_report.json](finetune-example/laya_train_report.json).

## Why these numbers are not evidence

- **Every holdout sentence was in the training data.** All 169 sentences in the 120 graded texts
  appear verbatim in the training texts. The example generator builds texts from a small pool of
  phrases with known answers, so the model can score 100% by memorizing them.
- **78 of the 120 graded texts were identical to a training text.** The export's leak guard compared
  text *and* context fields, so the same text with a different merchant tier or channel slipped
  through. Fixed after this run: the guard now compares the text alone. With the fix, the feedback
  example keeps only 62 training rows, and every graded sentence would still be in training, so the
  run was not repeated.

## What the run does show

- The whole loop works on a real Laya checkpoint: export → `laya.train` → a checkpoint loaded through
  a relative `./ft-checkpoint` spec → recalibration → per-question comparison → an 800 MB bundle.
- The model learns the labels' definitions quickly: 232 updates moved the scale question `urgency`
  from 22% to 100% on texts it had seen.
- CPU is workable for a few hundred rows (about 1 training item per second on 4 cores, 52 minutes
  here), but a GPU is still the practical choice.

## Next

Run the notebook on real feedback with `EXAMPLE = None`:
- graded rows: the teacher sample (100–150 rows);
- training rows: a few hundred other labelled rows, with at least 20–30 "yes" rows for each yes/no
  question.

That run says whether fine-tuning closes the M0 gap ([m0-spike.md](m0-spike.md)).
