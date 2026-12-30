# Risk-controlled adaptation at a fixed label budget

[Protocol](risk-adaptation-protocol.md) · [Prior learning curves](label-efficient.md) · [Metrics](../reports/risk_adaptation/comparison.json) · [Repeat counts](../reports/risk_adaptation/repeats.csv)

**Calibration accounted for most of the reduction in false zeros.** Adding a severe margin to the anchored head barely changed held-out decisions. With 200 labels and a 100/100 split, the largest recall gain over spending everything on calibration occurred on ODIR. Tianjin lost recall and made fewer false zeros. Keep the current five-grade research reference unchanged.

![Grade-zero recall and errors at 200 target labels](../reports/risk_adaptation/tradeoffs.png)

## Primary comparison

DINOv3 severe margin with 100 fitting and 100 calibration labels minus the frozen source with all 200 labels for calibration. Cells show paired differences in percentage points with conditional 95% intervals. Positive recall differences and negative error differences favor adaptation.

| Site | Counts for grades 0 / 1–4 / 3–4 | Recall | False zero | Severe to zero |
|---|---|---:|---:|---:|
| EyePACS | 1,615 / 673 / 121 | +1.30 (−0.07 to +2.61) | −0.36 (−1.90 to +1.10) | +0.25 (−1.82 to +1.82) |
| Tianjin | 364 / 136 / 7 | −4.95 (−8.32 to −1.73) | −2.79 (−6.84 to +0.66) | −2.86 (degenerate) |
| ODIR | 881 / 604 / 82 | +9.72 (+7.33 to +12.01) | +0.18 (−1.57 to +1.90) | +1.10 (−0.12 to +2.93) |

Each patient contributes the mean of their ten held-out decisions. The 2,000 bootstrap draws resample patients within grade and fold with paired decisions. Intervals condition on the fitted models, calibration partitions and folds, with no multiple-comparison adjustment. The Tianjin severe contrast is constant across these resamples because of sparse strata. Seven severe patients cannot establish reliable safety. Differences use unrounded means.

## What changes

The [previous study](label-efficient.md) found better grade-zero ranking after local adaptation, alongside many false zeros at the fixed threshold. Here every label used to set a threshold comes out of the same patient budget as training. Each model decides whether to call grade zero. The remaining patients stay unresolved. This evaluation does not assign a final grade or simulate a referral queue.

We reused the previous frozen bilateral features and the same five held-out folds, ten random orderings within each fold and two source fields. All fitting and calibration happen outside the test fold. Orderings come from the earlier study, with the fit prefix followed by a disjoint calibration suffix. No draw is replaced when it has few severe examples.

- **Severe margin** starts at each source-anchored head and finds the smallest squared change in weights and intercept that gives every severe fitting case a logit at most −1. A nonnegative least-squares solver checks feasibility and complementary slackness. If no severe examples are available, this is exactly the anchored head. The margin only constrains fitting logits.
- **Calibration** uses the nonzero patients in the calibration partition. With n such patients, a score must strictly exceed the floor((n + 1) / 10)-th largest score. Fewer than nine disables calls. Under exchangeability within this group, the split-conformal rank targets marginal false zeros of at most 10%. This allows individual repeats above 10%.
- **Agreement** requires both the margin head and the original source score to pass their separately computed thresholds on the same calibration partition.
- **Severity-aware conformal** also applies a 5% cutoff from grades 3–4 alone. A finite threshold needs at least 19 such calibration patients. **95% confidence** instead uses the prespecified binomial rank for a 10% nonzero-group risk limit, requiring at least 29 nonzero calibration patients. Its interpretation depends on independent sampling from the same distribution with a fixed fitted head. Neither rule silently relaxes its target.

The research targets are illustrative. Errors use the entire relevant patient group in the denominator, including unresolved patients. Zero calls can trivially suppress every error by disappearing. Interpret rates alongside recall and the number of enabled fits.

## Decisions at 200 labels

Cells give **grade-zero recall / false zero among grades 1–4 / false zero among grades 3–4**, as percentages. All rows use DINOv3. Historical fixed rows use all 200 labels for fitting. The current fixed row uses the same constrained scores as the severe-margin row, with no calibration applied. All adapted rows below it use 100 training and 100 calibration patients.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Previous anchored, fixed | 73.31 / 42.84 / 13.14 | 68.71 / 47.35 / 2.86 | 66.73 / 33.96 / 4.88 |
| Previous joint, fixed | 90.74 / 64.71 / 30.33 | 93.93 / 78.75 / 15.71 | 82.17 / 50.18 / 10.73 |
| Severe margin, fixed | 67.32 / 39.85 / 12.56 | 66.57 / 48.01 / 8.57 | 62.55 / 33.00 / 7.07 |
| Source, all 200 for calibration | 18.25 / 9.17 / 1.40 | 18.60 / 9.19 / 2.86 | 16.54 / 9.27 / 0.37 |
| Source, calibration suffix only | 17.00 / 8.71 / 1.32 | 16.32 / 8.90 / 2.86 | 14.04 / 7.75 / 0.00 |
| Anchored | 19.91 / 8.92 / 1.65 | 13.65 / 6.40 / 0.00 | 26.03 / 9.45 / 1.46 |
| Joint | 21.13 / 8.66 / 1.74 | 16.26 / 7.21 / 0.00 | 23.45 / 9.44 / 1.22 |
| **Severe margin** | 19.55 / 8.81 / 1.65 | 13.65 / 6.40 / 0.00 | 26.25 / 9.45 / 1.46 |
| Agreement | 8.04 / 3.37 / 0.17 | 5.74 / 2.06 / 0.00 | 7.92 / 3.69 / 0.00 |
| 95% confidence | 6.44 / 2.84 / 0.74 | 1.84 / 0.81 / 0.00 | 10.62 / 3.10 / 0.37 |
| Severe conformal | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

On EyePACS, moving from the fixed to calibrated threshold on the same margin scores lowered severe-to-zero from 12.56% to 1.65% and recall from 67.32% to 19.55%. Anchored and projected had the same severe-to-zero rates on all three main cohorts. In 14 of 50 Tianjin fits there was no severe patient to constrain.

The projected rule exceeded 10% false zeros in 3, 0 and 4 of ten repeats respectively. The confidence rule exceeded it in none, but had finite cutoffs in only 28, 17 and 50 of 50 fits. Requiring agreement reduced severe-to-zero to 0.17%, 0% and 0%, with recall of only 5.74–8.04%. The severe conformal rule was disabled in every allocation on both screens and encoders. Its zero errors reflect zero calls.

## Spending the label budget

Each cell shows the same three percentages for the DINOv3 severe-margin rule. Allocation is fitting / calibration. The last three rows share the same 200-patient sample at each fold and repeat.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| 5 / 5 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 12 / 13 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 25 / 25 | 9.04 / 4.23 / 0.99 | 3.60 / 2.06 / 0.00 | 11.29 / 5.83 / 1.10 |
| 50 / 50 | 15.62 / 7.55 / 1.65 | 12.61 / 5.96 / 0.00 | 23.96 / 10.20 / 2.20 |
| 50 / 150 | 20.40 / 9.72 / 1.98 | 16.24 / 8.16 / 0.00 | 23.41 / 9.22 / 1.46 |
| 100 / 100 | 19.55 / 8.81 / 1.65 | 13.65 / 6.40 / 0.00 | 26.25 / 9.45 / 1.46 |
| 150 / 50 | 16.19 / 6.69 / 1.16 | 10.38 / 5.81 / 0.00 | 23.85 / 7.45 / 0.98 |

At budgets 10 and 25 the projected rule never had enough calibration negatives on any main site. At 50 it could make calls in 20, 13 and 32 of 50 fits respectively. At 100 labels ODIR averaged 10.20% false zeros, above the nominal target. With 200 labels, spending 150 on calibration gave the highest observed recall of these splits on EyePACS and Tianjin. The equal split led on ODIR. These comparisons also differ in realized error rates.

## Ranking at equal error

Cells show **AUROC / recall (%) at exactly 10% false zeros**. These fold-averaged ROC values use the held-out labels to interpolate the curve and serve only as a diagnostic. They cannot be used to select a threshold for a future patient. Adapted heads use 100 fitting cases.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Source | 0.673 / 21.11 | 0.554 / 16.50 | 0.616 / 19.29 |
| Anchored | 0.689 / 22.89 | 0.637 / 20.48 | 0.712 / 30.07 |
| Joint | 0.699 / 23.43 | 0.633 / 19.90 | 0.708 / 27.62 |
| Severe margin | 0.689 / 23.04 | 0.637 / 20.45 | 0.712 / 30.21 |

On Tianjin, the margin head ranked better than the source at matched error, yet its calibrated recall was lower at the realized thresholds. The reduced calibration sample and the conservative discrete rank matter for interpreting this result. The matched-error comparison gives no evidence of a large advantage from the margin over ordinary anchored fitting.

## Sensitivity and next decision

- On strict EyePACS and strict ODIR, projected versus all-calibration source recall was 16.03% versus 14.36% and 23.48% versus 18.21%. Corresponding false-zero rates were 6.99% versus 8.96% and 8.43% versus 10.14%.
- Strict Tianjin allowed at most 50 of the requested labels. At 25/25 the projected rule never enabled. The source using all 50 for calibration enabled in 36 of 50 fits and achieved 8.74% recall and 8.10% false zeros. This screen contains one severe patient.
- With Atto at 100/100, projected recall was 15.41%, 15.60% and 20.86%, with false zeros of 8.59%, 8.82% and 8.84% on the three respective main sites.
- The [prior five-grade system](grade-zero.md) uses a 20% referral queue and makes a final grade decision for every patient. Its severe-to-zero rates were 3.14%, 0% and 1.22%. Here the projected rule calls only 16.39%, 11.68% and 19.42% of patients zero and leaves the rest unresolved. A deployment comparison needs a complete downstream decision policy and an independent cohort.

Prioritize an independently sampled calibration cohort with enough adjudicated severe patients. Evaluate a fixed downstream referral budget and report the fate of every unresolved patient. An enriched severe sample would need a separate representative sample to calibrate overall nonzero risk.

## Scope and reproduction

These are repeated retrospective experiments on previously examined cohorts. ODIR labels are [keyword-derived proxies](dro-defer.md#new-external-data). The strict screens overlap the main samples. The 697 reserved APTOS images were not used. No model or policy was promoted.

Follow the [prior setup](label-efficient.md#reproduce) and keep its aggregate CSV and JSON for consistency checks. The runner needs the local feature caches. The chart and report tests run from committed aggregates.

```bash
python -m modules.diabetic_retinopathy.evaluation.risk_curves
python -m modules.diabetic_retinopathy.evaluation.plot_risk_adaptation
python -m pytest -q tests/test_risk_adaptation.py tests/test_risk_curves.py tests/test_risk_adaptation_reports.py
```

The JSON keys encode total budget and fitting count. For example, `200_50` uses 50 training and 150 calibration patients for adapted models. The source-all comparator always uses the entire budget for calibration. The source-suffix comparator uses the same calibration subset as the adapted heads. The repeat CSV contains aggregate counts only. Across 76 site, encoder and allocation combinations, nine rules and ten repeats give 6,840 rows. The runner reproduced 4,200 prior fold results, including reused 50-patient prefixes shared by different budget splits.
