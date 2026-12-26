# M0 spike: reviews-v1

- Labelled rows: 120 · questions: 8 · device: cpu
- Load: 5.7 s · real-time tag(): median 1.085 s (max 1.243 s) · batched: 1.245 s/row → 5,000 rows ≈ 103.7 min
- yes/no encoding: `true` = the question's statement, `false` = `The text does not say this.`
- **NO-GO**: 1/8 questions reach ≥ 85% accepted-accuracy at ≥ 60% coverage and balanced accuracy ≥ 0.75 after temperature fit

| attribute | status | n | accuracy | macro_f1 | ece_before | ece_after | temperature | threshold | coverage | accepted_accuracy | balanced_accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mentions_delivery | weak | 120 | 0.86 | 0.70 | 0.08 | 0.06 | 1.40 | 0.50 | 1.00 | 0.86 | 0.67 |
| mentions_packaging | failing | 120 | 0.88 | 0.47 | 0.08 | 0.10 | 1.08 | 0.50 | 1.00 | 0.88 | 0.49 |
| mentions_price_value | failing | 120 | 0.78 | 0.44 | 0.14 | 0.20 | 1.78 | 0.50 | 1.00 | 0.78 | 0.49 |
| quality_complaint | weak | 120 | 0.85 | 0.64 | 0.09 | 0.09 | 1.28 | 0.50 | 1.00 | 0.85 | 0.61 |
| sizing_issue | failing | 120 | 0.81 | 0.55 | 0.14 | 0.09 | 1.74 | 0.50 | 1.00 | 0.81 | 0.56 |
| would_recommend | trusted | 120 | 0.87 | 0.71 | 0.06 | 0.04 | 0.72 | 0.58 | 0.94 | 0.89 | 0.75 |
| mentions_repeat_purchase | failing | 120 | 0.82 | 0.49 | 0.09 | 0.05 | 1.36 | 0.50 | 1.00 | 0.82 | 0.50 |
| main_topic | weak | 120 | 0.50 | 0.51 | 0.30 | 0.08 | 2.49 | 0.66 | 0.23 | 0.82 | 0.67 |

