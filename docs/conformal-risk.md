# Conformal prediction and risk control under dataset shift

**How much review would it take to meet an error target?** On Messidor-2, the confidence rule calibrated for 20% error sent 290 of 350 images for review. Among the remaining 60, ten grades were wrong. On balanced DDR, it sent 152 of 250 for review and 50 of the remaining 98 grades were wrong. The same APTOS policy gave very different results on the two cohorts.

[Protocol](conformal-protocol.md) · [Frozen thresholds](../reports/conformal/locks.json) · [1,800 operating points](../reports/conformal/summary.csv) · [Counts and intervals](../reports/conformal/comparison.json)

![Coverage, error among accepted grades and severe undercalls for the primary ensemble](../reports/conformal/comparison.png)

The [previous study](selective-prediction.md) ranked predictions for review. We kept its models and images, then calibrated three different objectives. All tables use the prespecified static DINOv3 source GroupDRO ensemble, averaging probabilities across five seeds. Referrals are simulated. We have no observations of reviewer decisions.

## 1. Does the set contain the reference grade?

Each set can contain zero to five grades. At nominal 90% coverage, LAC included 253 of 280 calibration labels with a mean of 1.97 grades per image. This is a calibration check. The two external samples give the following results.

| Set method | Messidor-2 hits | Mean size | DDR hits | Mean size |
|---|---:|---:|---:|---:|
| LAC | 306/350 (87.4%) | 2.10 | 149/250 (59.6%) | 1.80 |
| Deterministic APS | 309/350 (88.3%) | 2.13 | 150/250 (60.0%) | 1.81 |
| Ordinal interval | 316/350 (90.3%) | 2.38 | 158/250 (63.2%) | 1.98 |
| Mondrian LAC | 299/350 (85.4%) | 2.28 | 168/250 (67.2%) | 1.97 |

The ordinal interval reached 90% overall on Messidor-2 but covered only **one of seven** grade 4 images. Mondrian covered all seven. These counts are too small to establish grade-specific reliability. On DDR, even Mondrian covered just 16 of 50 grade 2 images. The descriptive 95% intervals for LAC coverage were 83.5–90.7% and 53.2–65.7%, respectively.

We also evaluated a referral rule that accepts only a singleton matching the original top prediction. For LAC this left 91 accepted grades on Messidor-2 and 106 on DDR. Their errors were 21/91 (23.1%) and 57/106 (53.8%). A set coverage target alone says little about the error rate among singletons.

## 2. How often is an accepted grade wrong?

The prior confidence rule targeted 80% retention on APTOS. The new rules target at most 20% exact-grade error among accepted predictions. Each cell reports the observed workload or error fraction. Different rules select different subsets.

| Rule | Messidor-2 accepted | Errors among accepted | DDR accepted | Errors among accepted |
|---|---:|---:|---:|---:|
| No referrals | 350/350 | 130/350 (37.1%) | 250/250 | 162/250 (64.8%) |
| Prior confidence | 234/350 | 69/234 (29.5%) | 206/250 | 124/206 (60.2%) |
| Confidence, 20% | 60/350 | 10/60 (16.7%) | 98/250 | 50/98 (51.0%) |
| Entropy, 20% | 80/350 | 18/80 (22.5%) | 116/250 | 60/116 (51.7%) |
| Learned error predictor, 20% | 205/350 | 55/205 (26.8%) | 146/250 | 87/146 (59.6%) |

Confidence reduced observed error relative to the prior rule at the cost of 174 additional reviews on Messidor-2 and 108 on DDR. Its descriptive 95% error intervals were **8.3–28.5%** and **40.7–61.3%**. Even on Messidor-2 the data leave substantial uncertainty around the 20% target.

Each score had ten candidate cutoffs fixed using 280 APTOS fit groups. We used a disjoint calibration split of 280 groups and one-sided Clopper–Pearson bounds with a Bonferroni allocation of 0.05/30 per candidate within each ensemble. We chose the eligible cutoff retaining the most calibration images for each score. Confidence retained 70 with one error and an upper bound of 11.72%. At a 10% budget no score qualified on the primary ensemble. Referring everyone leaves the error rate undefined.

## 3. How often does a severe case receive an accepted low grade?

A miss is a grade 3–4 image assigned a grade below 3 and kept without review. The denominator includes **all** grade 3–4 images, including referrals. Conformal risk control (CRC) keeps high predictions and refers low predictions when the combined probability of grades 3–4 reaches the cutoff. With 35 severe calibration cases, the 10% rule allowed two misses, giving a corrected loss of (2 + 1)/(35 + 1) = 8.33%.

| Rule | Messidor-2 reviewed | Severe misses | DDR reviewed | Severe misses |
|---|---:|---:|---:|---:|
| No referrals | 0/350 | 6/22 | 0/250 | 50/100 |
| Prior confidence | 116/350 | 2/22 | 44/250 | 33/100 |
| Confidence, 20% exact-grade error | 290/350 | 0/22 | 152/250 | 7/100 |
| CRC, 10% severe misses | 42/350 | 0/22 | 26/250 | 28/100 |
| CRC, 5% severe misses | 226/350 | 0/22 | 87/250 | 4/100 |

On Messidor-2 the 10% rule kept 308 grades with **114 grading errors** despite zero retained severe undercalls. The descriptive 95% interval for severe misses was 0–15.4%. On DDR it kept 224 grades with 138 errors, and the severe miss interval was 19.5–37.9%. The stricter 5% rule reduced DDR misses to four at the cost of 61 additional reviews. Both budgets were specified before scoring. Choosing a cutoff after examining these results would require fresh validation.

## Robustness and limits

- Across six ensembles and five settings each, zero of 30 reached 90% LAC coverage on either cohort. Four met the confidence rule's 20% observed error target on Messidor-2 and zero on DDR. For the 10% severe miss target the counts were 21 and zero. These comparisons share images and models.
- Removing perceptual overlap candidates left 216 Messidor-2 and 215 DDR images. The primary LAC coverage, confidence error and CRC miss rates were 86.6%, 18.9% and 0% on Messidor-2 and 59.5%, 51.9% and 27.2% on DDR.
- The online stress tests apply frozen static thresholds to four [adaptation methods](test-time-adaptation.md). We pool counts over five orders of the same images. The prior five policies retain their original mode-specific cutoffs. The CSV reports counts per order, rates as fractions and undefined values as blanks. Use `set_coverage` for label inclusion and `coverage` for retention.
- [Split conformal coverage](https://arxiv.org/abs/2107.07511) and [CRC expected loss](https://arxiv.org/abs/2208.02814) rely on exchangeability. The [selective error bounds](https://arxiv.org/abs/1705.08500) use an independent sampling model. Stratified calibration, prior validation reuse, unknown patient linkage, cohort shift and online dependence limit interpretation. The reported two-sided exact binomial intervals are descriptive, image-level diagnostics for three static rates. There is no guarantee of external or clinical performance.

A useful next experiment would reserve independent, patient-disjoint calibration and evaluation samples at each target site, then compare source and local thresholds on the same untouched cases at prespecified review budgets.

## Reproduce

First complete the [selective prediction steps](selective-prediction.md#design-and-reproduction). From the project root run

```bash
python -m modules.diabetic_retinopathy.evaluation.fit_conformal
python -m modules.diabetic_retinopathy.evaluation.compare_conformal
python -m modules.diabetic_retinopathy.evaluation.plot_conformal
python -m pytest -q
```

Calibration verifies the original group fingerprints and learned selectors. The comparison recomputes the locks, checks target audits and requires exact agreement with the prior full and nominal 80% referral results. No target labels enter fitting. The 697 APTOS test images remain reserved. The plot can also be rebuilt from the committed JSON alone.

See [target data and controls](multisource.md#data-and-controls) for the third-party Messidor-2 grades and grade-balanced DDR sampling. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
