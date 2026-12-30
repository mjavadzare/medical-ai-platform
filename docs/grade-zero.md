# Grade-zero failure analysis

**Keep the existing decision rule as the research reference.** Giving grade zero four times its original weight recovered 7.51–10.69 percentage points of grade-zero recall. It also raised false-zero rates by 3.97–5.97 points, exceeding the source allowance on every main site. The score itself separated grade zero from other grades poorly outside DeepDRiD. A threshold change alone cannot fix that loss of ranking quality.

[Protocol](grade-zero-protocol.md) · [Source selection](../reports/grade_zero/threshold.json) · [2,400 confusion matrices](../reports/grade_zero/runs.csv) · [Comparisons and intervals](../reports/grade_zero/comparison.json) · [Image and feature probes](../reports/grade_zero/shift.json)

![Distribution of predictions for true grade zero and guarded threshold tradeoffs](../reports/grade_zero/failures.png)

## Main comparison

The [prespecified comparison](https://github.com/mjavadzare/medical-ai-platform/commit/eb719ab) uses the higher eye grade for each patient and refers 20% rounded up to DINOv3. Grade-zero recall is the fraction of reference zeros correctly assigned zero. The false-zero rate is the fraction of reference grades 1–4 assigned zero. A severe miss is a grade 3–4 case predicted below 3. Cost counts one per incorrect grade and four extra per severe miss.

Each change below is joint risk KD with risk-constrained routing minus the original patient-only system. Parentheses show paired 95% intervals. Rate differences are in percentage points. These comparisons include changes to both graders and routing.

| Measure | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Patients / grade zero / referred | 2,288 / 1,615 / 458 | 500 / 364 / 100 | 1,485 / 881 / 297 |
| Grade-zero recall | +11.96 (+10.51 to +13.42) | +8.08 (+5.60 to +10.50) | +4.72 (+3.29 to +6.36) |
| True zero graded 3–4 | +8.98 (+7.79 to +10.24) | +2.42 (+0.88 to +4.01) | −0.52 (−1.98 to +0.91) |
| False-zero rate | +4.67 (+2.97 to +6.48) | +5.00 (+0.73 to +9.26) | +2.25 (+0.96 to +3.64) |
| Severe miss rate | −16.20 (−21.49 to −11.07) | −5.71 (−14.29 to 0) | +0.73 (−2.44 to +3.66) |
| Mean cost | −0.1065 (−0.1243 to −0.0889) | −0.0420 (−0.0652 to −0.0212) | −0.0215 (−0.0382 to −0.0061) |

Changing only the router from constrained to [group DRO](dro-defer.md) reduced zero recall by 0.50 points on EyePACS (−0.81 to −0.27), 0.27 on Tianjin (−1.04 to +0.49) and 0.50 on ODIR (−0.84 to −0.18). Predicted grades 3–4 among zeros increased by 1.68, 0.49 and 1.32 points, respectively.

## What the models predicted

These rows describe the joint constrained system. The first five rows use only grade-zero patients as the denominator. The last two give the contribution of grade zero to all exact errors. Equal grade weighting averages class-conditional errors over observed classes with referral decisions fixed.

| Measure | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Predicted 0 | 22.82% | 22.09% | 16.28% |
| Predicted 1 | 35.37% | 39.95% | 51.12% |
| Predicted 2 | 23.00% | 30.66% | 20.73% |
| Predicted 3 | 18.33% | 5.82% | 10.51% |
| Predicted 4 | 0.48% | 1.48% | 1.36% |
| Zero share of all errors | 73.57% | 77.63% | 67.88% |
| Same share with equal grade weights | 23.97% | 20.44% | 28.10% |

Class frequencies amplify the total burden. They cannot explain the low conditional recall. The [oracle study](oracle-defer.md) reported the share among **shared** errors, a different denominator. Free selection between the two frozen grades could recover grade zero for at most 31.49%, 80.27% and 22.41% of true zeros, respectively. This label-aware bound can change when the grade rule itself changes.

Referral corrected 36.2, 53.6 and 17.4 Atto zero errors on average and introduced 21.0, 0.6 and 16.0 new ones. For 24.21%, 25.82% and 21.48% of all true zeros, both eye heads predicted zero while the selected patient head gave a higher grade. At least one eye head gave a nonzero prediction alongside the patient error in another 52.97%, 52.09% and 62.25%. These are disagreement counts. Replacing the patient rule would also affect nonzero cases.

## Historical methods

Each cell gives **grade-zero recall / false-zero rate**, both in percent. Higher recall and lower false-zero rates are preferable. Routed methods use equal capacity. Standalone models use 0% or 100%. Uniform is expected random assignment at the same capacity. We reproduced all 2,400 earlier outcomes across both screens and all available budgets.

| Student / policy | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Original / patient-only | 10.86 / 7.22 | 14.01 / 14.12 | 11.56 / 4.93 |
| Encoder-specific / patient-only | 16.64 / 10.52 | 14.18 / 17.50 | 12.53 / 5.70 |
| Consensus KD / patient-only | 22.35 / 12.01 | 19.40 / 20.00 | 15.07 / 6.13 |
| Combined KD / Atto alone | 21.91 / 10.97 | 7.58 / 4.71 | 16.23 / 7.28 |
| Combined KD / DINOv3 alone | 16.54 / 9.06 | 79.84 / 77.35 | 10.15 / 3.94 |
| Combined KD / patient-only | 22.13 / 12.33 | 20.49 / 20.00 | 15.87 / 6.79 |
| Combined KD / direct severity | 20.97 / 11.32 | 20.71 / 17.79 | 14.82 / 6.19 |
| Combined KD / low confidence | 20.89 / 10.43 | 20.82 / 17.94 | 14.94 / 6.13 |
| Combined KD / uniform expectation | 20.83 / 10.59 | 22.03 / 19.24 | 15.01 / 6.62 |
| Combined KD / cost regression | 22.56 / 11.95 | 23.35 / 17.94 | 16.21 / 7.25 |
| Combined KD / risk-constrained | 22.65 / 12.04 | 23.57 / 17.65 | 16.25 / 7.22 |
| Combined KD / expanded mean | 22.65 / 12.04 | 23.57 / 17.65 | 16.25 / 7.22 |
| Combined KD / group DRO | 22.37 / 11.98 | 22.69 / 18.24 | 16.05 / 7.09 |
| Joint risk KD / Atto alone | 21.88 / 10.79 | 7.53 / 4.56 | 16.12 / 7.32 |
| Joint risk KD / DINOv3 alone | 16.54 / 9.06 | 79.84 / 77.35 | 10.15 / 3.94 |
| Joint risk KD / patient-only | 22.13 / 11.86 | 20.22 / 20.00 | 15.71 / 6.79 |
| Joint risk KD / direct severity | 21.08 / 11.20 | 20.49 / 17.79 | 14.89 / 6.26 |
| Joint risk KD / low confidence | 20.92 / 10.37 | 20.66 / 18.09 | 14.87 / 6.09 |
| Joint risk KD / uniform expectation | 20.81 / 10.44 | 21.99 / 19.12 | 14.92 / 6.64 |
| Joint risk KD / cost regression | 22.80 / 12.01 | 23.08 / 18.38 | 16.21 / 7.19 |
| Joint risk KD / risk-constrained | 22.82 / 11.89 | 22.09 / 19.12 | 16.28 / 7.19 |
| Joint risk KD / expanded mean | 22.84 / 11.92 | 22.14 / 19.12 | 16.25 / 7.25 |
| Joint risk KD / group DRO | 22.33 / 11.80 | 21.81 / 18.38 | 15.78 / 6.95 |

On Tianjin, DINOv3 predicted zero for 79.84% of true zeros and 77.35% of patients with grades 1–4. Its zero-versus-rest AUROC was 0.556. Frequent zero predictions therefore account for much of the apparent advantage in zero recall.

## Threshold transfer

We froze the [fourfold multiplier](https://github.com/mjavadzare/medical-ai-platform/commit/ed848e0) using only the 200 DeepDRiD training patients' nested out-of-fold grader predictions. The source router had used these patients for fitting. Across two single-field simulations and five seeds, we maximized macro recall with an allowance of two additional percentage points of false zeros. The multiplier increased source zero recall from 86.08% to 90.39% and false zeros from 7.52% to 9.46%. Macro recall barely changed, from 61.49% to 61.50%. We kept queues and all existing predictions of grades 3–4 fixed.

| Guarded fourfold weighting versus unchanged argmax | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Grade-zero recall | 22.82% → 33.51% | 22.09% → 32.09% | 16.28% → 23.79% |
| Change in points (95% interval) | +10.69 (+9.70 to +11.55) | +10.00 (+8.13 to +11.76) | +7.51 (+6.38 to +8.54) |
| False-zero rate | 11.89% → 17.86% | 19.12% → 23.09% | 7.19% → 11.59% |
| Change in points (95% interval) | +5.97 (+4.90 to +7.04) | +3.97 (+2.50 to +5.88) | +4.40 (+3.41 to +5.43) |
| Mean cost | 0.7781 → 0.7113 | 0.7624 → 0.6960 | 0.7902 → 0.7550 |
| Macro recall | 35.64% → 35.93% | 23.77% → 24.65% | 40.40% → 40.55% |

The severe miss rate stays fixed by construction. A severe patient already assigned grade 1 or 2 may still move to zero. On EyePACS the fraction of severe cases assigned zero increased from 3.14% to 3.97%. Removing the guard raised the overall severe miss rate from 18.51% to 19.50% there. The sweep covers both settings at factors 1, 2, 4, 8, 16 and 32. No target-specific setting was selected. Even on the overlapping strict screens, the guarded false-zero rate rose from 13.86% to 18.26%, 18.10% to 22.86% and 8.06% to 12.40%, respectively.

## Ranking, features and image sensitivity

We ranked patients by the log ratio of the selected model's grade-zero probability to its largest competing probability, with grade zero as the positive class. Among true zeros the model ranked zero second in 22.98%, 22.47% and 21.52% of cases. It ranked zero last in 13.76%, 13.85% and 18.66%.

| AUROC | DeepDRiD validation | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|---:|
| Atto, zero vs 1–4 | 0.968 | 0.649 | 0.588 | 0.651 |
| DINOv3, zero vs 1–4 | 0.968 | 0.652 | 0.556 | 0.641 |
| Joint constrained, zero vs 1–4 | 0.967 | 0.646 | 0.568 | 0.647 |
| Source centroid axis, Atto | 0.916 | 0.586 | 0.550 | 0.645 |
| Source centroid axis, DINOv3 | 0.931 | 0.638 | 0.541 | 0.605 |

Joint constrained separation was weakest against grades 1–2 (0.607, 0.555 and 0.611). Separation against grades 3–4 was higher (0.827, 0.800 and 0.882). Tianjin has just seven severe patients.

For each encoder and field we averaged the two eye embeddings, standardized using only DeepDRiD training patients and projected onto the direction between nonzero and zero class means. Relative to that source centroid separation, external zero means shifted by 1.50, 1.82 and 1.17 times for Atto and 1.61, 1.98 and 1.27 times for DINOv3. The validation shifts were 0.31 and 0.35. This measures transfer on a fixed direction. It does not establish loss of information throughout the representation.

We reused the [image stress controls](domain-failure.md) on the same 100 DeepDRiD validation patients including 30 zeros. Each field was used separately with a new referral ranking, then results were averaged.

| Input | Zero recall | False-zero rate | Zero AUROC |
|---|---:|---:|---:|
| Original | 93.33% | 9.00% | 0.967 |
| Shrink with padding | 99.67% | 12.29% | 0.970 |
| Downsample and restore | 93.67% | 9.43% | 0.974 |
| Reduce contrast | 98.33% | 12.14% | 0.966 |
| Shrink and reduce contrast | 100.00% | 18.00% | 0.962 |

These specific perturbations did not reproduce the external decline. Other acquisition differences, training imbalance, label differences and selection effects remain possible. To separate representation transfer from decision-head transfer, next compare source-trained and within-site cross-fitted zero-versus-rest probes on the same frozen embeddings. Keep those diagnostics separate from external validation.

## Scope and reproduction

Results average five matched seeds. Each of 2,000 paired patient draws preserves observed grade counts, shares patient indices across seeds and reranks referrals. Intervals condition on the fitted models and observed mix. Secondary analyses have no adjustment for multiplicity. All three datasets informed the research. [ODIR](dro-defer.md#new-external-data) has keyword-derived labels. The study leaves the application and reserved APTOS outcomes unchanged.

Complete the [oracle setup](oracle-defer.md#reproduce) including the [verified image stress features](robust-grading.md#reproduce). Only aggregate results and plots are published.

```bash
python -m modules.diabetic_retinopathy.evaluation.grade_zero_source
python -m modules.diabetic_retinopathy.evaluation.compare_grade_zero
python -m modules.diabetic_retinopathy.evaluation.grade_zero_shift
python -m modules.diabetic_retinopathy.evaluation.plot_grade_zero
python -m pytest -q
```
