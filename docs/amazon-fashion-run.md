# Fine-tuning on real reviews (Amazon Fashion, 2026-12)

The first fine-tune on real text. The reviews are 550 Amazon Fashion reviews from
[McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
There are 150 graded (holdout) reviews and 400 training reviews, with no overlap.
[`scripts/make_amazon_fashion_testset.py`](../scripts/make_amazon_fashion_testset.py) rebuilds the
same rows. This repository holds only review ids, labels and results, never review text.

**Result: 6 of 8 questions trusted after fine-tuning, up from none.** Two questions got worse:
- `mentions_repeat_purchase` now always answers "no".
- `main_topic` now picks only `product_quality` or `size_fit`.

Both have lopsided training labels; see below.

## Setup

| | |
| --- | --- |
| Spec | [`amazon-fashion/amazon-fashion-v1.yaml`](amazon-fashion/amazon-fashion-v1.yaml): 7 yes/no questions + `main_topic` (6 options) |
| Base model | Laya English encoder, as pinned by Lattice |
| Labels | Claude labelled every row from the spec's definitions. No person has checked them. Graded: [`graded_labels.jsonl`](amazon-fashion/graded_labels.jsonl); training: [`train_labels.jsonl`](amazon-fashion/train_labels.jsonl) |
| Training data | 400 reviews × 8 questions = 3,200 items, split by Laya into 2,880 train and 320 for its own temperature fit |
| Settings | 2 epochs, micro-batch 2, grad-accum 8, gradient checkpointing, `rlcd` loss (Laya's default); 360 optimizer updates |
| Hardware | 4-core CPU, no GPU; peak memory about 7.7 GB (micro-batch 8 ran out of the 16 GB machine) |
| Time | fine-tune 183 min, recalibration about 8 min |

## Results

Lattice calibration on the 150 graded reviews, before and after. `bal` is balanced accuracy: the
average of each answer's hit rate. It exposes a model that always gives the common answer.

| question | graded "yes" | before | after | acc@τ before → after | bal before → after |
| --- | --- | --- | --- | --- | --- |
| mentions_delivery | 8 | weak | **trusted** | 0.95 → 0.97 | 0.68 → 0.87 |
| mentions_packaging | 6 | weak | **trusted** | 0.96 → 0.99 | 0.74 → 0.91 |
| mentions_price_value | 39 | failing | **trusted** | 0.79 → 0.93 | 0.60 → 0.94 |
| quality_complaint | 41 | weak | **trusted** | 0.81 → 0.91 | 0.68 → 0.90 |
| sizing_issue | 40 | weak | **trusted** | 0.83 → 0.94 | 0.69 → 0.90 |
| would_recommend | 8 | weak | **trusted** | 0.81 → 0.97 (coverage 71% → 100%) | 0.90 → 0.86 |
| mentions_repeat_purchase | 14 | weak | failing | 0.82 → 0.91 | 0.61 → **0.50** |
| main_topic (choice) | — | failing | failing | 0.78 → 0.85 | 0.61 → **0.26** |

- **Disagreements with the labels:** 206 before, 81 after.
- **Laya's own check** (320 items, in-sample, not held out): accuracy 0.83 → 0.93, ECE 0.058 → 0.045.

Raw files: [comparison.csv](amazon-fashion-run/comparison.csv),
[calibration-base.json](amazon-fashion-run/calibration-base.json),
[calibration-ft.json](amazon-fashion-run/calibration-ft.json),
[laya_train_report.json](amazon-fashion-run/laya_train_report.json).

## What went wrong on two questions

- **`mentions_repeat_purchase` collapsed to "no".** It answers "no" to all 150 graded reviews and misses
  all 14 "yes" reviews, each with nearly the same confidence (p ≈ 0.91). Only 44 of the 400 training rows (11%) are
  "yes". Most logged steps in epoch 2 had a loss of 0. The likely cause: the
  policy-gradient part of `rlcd` stops learning once the model confidently gives the common answer.
- **`main_topic` collapsed to two options.** It never picks `delivery`, `price_value`,
  `customer_service` or `other`, and 12 of the 27 `size_fit` reviews became `product_quality`.
  Training was 84% `product_quality` (337 of 400 rows) and had only 1–5 rows for each rare option.
- Accuracy went up on both questions; balanced accuracy is what shows the damage. Calibration flags
  both as failing, so `lattice run` refuses them unless `--force`.

## How to read these numbers

- **Labels are Claude's, not a person's.** The model may be learning Claude's reading of each
  question. Spot-check the graded labels before trusting the statuses.
- **Rare questions rest on few "yes" rows.** `delivery`, `packaging` and `would_recommend` have only 6–8
  graded "yes" reviews each. One more miss can move a question from trusted to weak.
- **One run, one seed, CPU only.** The run was not repeated.

## Next

- Balance the training rows for rare answers: oversample "yes" rows, or pick extra training rows with
  `--pre-tag` so they include more of them. Retrain `repeat_purchase` and `main_topic`.
- Or drop `main_topic` and ask one yes/no question per topic. The yes/no questions trained well.
- Keep a fine-tuned model only for the questions it improved. Today `lattice improve` switches the
  whole spec when the overall score is better. Here that would turn on 6 trusted questions and break
  `repeat_purchase`, which calibration still blocks.
