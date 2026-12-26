# M0 spike: feedback-v1

- Labelled rows: 120 · questions: 8 · device: cpu
- Load: 6.3 s · real-time tag(): median 1.068 s (max 1.451 s) · batched: 1.047 s/row → 5,000 rows ≈ 87.2 min
- yes/no encoding: `true` = the question's statement, `false` = `The text does not say this.`
- **NO-GO**: 3/8 questions reach ≥ 85% accepted-accuracy at ≥ 60% coverage and balanced accuracy ≥ 0.75 after temperature fit

| attribute | status | n | accuracy | macro_f1 | ece_before | ece_after | temperature | threshold | coverage | accepted_accuracy | balanced_accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| is_bug | trusted | 120 | 0.86 | 0.86 | 0.10 | 0.10 | 1.00 | 0.50 | 1.00 | 0.86 | 0.86 |
| is_feature_request | failing | 120 | 0.79 | 0.63 | 0.14 | 0.13 | 1.38 | 0.50 | 1.00 | 0.79 | 0.62 |
| mentions_multiple_customers | trusted | 120 | 0.84 | 0.73 | 0.10 | 0.06 | 0.66 | 0.54 | 0.94 | 0.88 | 0.90 |
| describes_product_wide_behaviour | weak | 120 | 0.65 | 0.48 | 0.14 | 0.15 | 1.34 | 0.67 | 0.57 | 0.84 | 0.92 |
| single_order_incident | trusted | 120 | 0.88 | 0.79 | 0.13 | 0.08 | 0.71 | 0.50 | 1.00 | 0.88 | 0.76 |
| mentions_competitor | failing | 120 | 0.91 | 0.55 | 0.05 | 0.06 | 1.14 | 0.50 | 1.00 | 0.91 | 0.54 |
| churn_risk_language | weak | 120 | 0.91 | 0.61 | 0.07 | 0.02 | 0.68 | 0.52 | 0.99 | 0.92 | 0.61 |
| urgency | failing | 120 | 0.23 | 0.10 | 0.41 | 0.17 | 3.02 | 0.25 | 1.00 | 0.23 | 0.18 |

- warning: describes_product_wide_behaviour: only 6 'yes' labels; metrics are noisy. Label more (teacher-sample oversamples rare yes when given --pre-tag).
- warning: churn_risk_language: only 9 'yes' labels; metrics are noisy. Label more (teacher-sample oversamples rare yes when given --pre-tag).
