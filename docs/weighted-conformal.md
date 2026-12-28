# Weighted conformal prediction under distribution shift

**Neither representation produced useful 90% coverage without local labels on the primary ensemble.** Probability weighting reduced the average set size but excluded the correct grade more often. Embedding weighting returned all five grades for every screened Messidor-2 image and 96.3% of screened DDR images. Among the strategies tested, a small random sample of local grades remains a more useful calibration reference.

[Protocol](weighted-conformal-protocol.md) · [1,680 operating points](../reports/weighted_conformal/summary.csv) · [168 paired contrasts](../reports/weighted_conformal/paired.csv) · [Primary split counts](../reports/weighted_conformal/primary_splits.csv)

![Coverage, mean candidate grades, all-grade sets and effective sample size by cohort](../reports/weighted_conformal/comparison.png)

## Matched evaluation

The primary model is the static DINOv3 source GroupDRO ensemble of five heads. Each of 30 permutations gives the weighted methods a pool of 100 target images without grades. After perceptual screening, the remaining 116 Messidor-2 or 115 DDR images per split are scored in common by every policy. We replayed all 1,392 [previous study](semi-conformal.md) rows before publishing the comparison. The 288 new rows cover two cohorts, two screens, six models, three target pool sizes, two representations and two clipping settings.

Coverage is the fraction of images whose prediction set contains the reference grade. The gap averages the absolute difference from 90% within each split, in percentage points (pp). Shortfall averages only the deficit, assigning zero when coverage reaches 90%. Size is the mean number of grades in the set.

| Method | Target grades | Messidor-2 coverage | Gap (pp) | Size | DDR coverage | Gap (pp) | Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source APTOS | 0 | 86.3% | 3.77 | 2.11 | 60.1% | 29.86 | 1.83 |
| Weighted probabilities | 0 | 82.0% | 7.99 | 1.69 | 55.4% | 34.55 | 1.63 |
| Weighted embeddings | 0 | 100.0% | 10.00 | 5.00 | 98.2% | 8.17 | 4.88 |
| Random | 20 | 90.7% | 5.30 | 2.45 | 91.1% | 6.09 | 3.32 |
| Active | 20 | 90.9% | 5.48 | 2.49 | 91.1% | 4.64 | 3.33 |
| SemiCP | 20 | 88.6% | 6.14 | 2.32 | 89.1% | 6.61 | 3.29 |
| Random | 50 | 89.6% | 3.94 | 2.33 | 90.2% | 3.80 | 3.26 |
| Random | 100 | 89.9% | 3.14 | 2.35 | 90.5% | 3.01 | 3.27 |
| ACI | 50 + feedback | 90.5% | 0.95 | 2.42 | 90.2% | 0.78 | 3.26 |

The source baseline uses no target pool. Weighted methods use all 100 unlabeled images in this table. Active selection can inspect all 100 predictions. SemiCP sees 20 labeled and 80 unlabeled examples. ACI receives a new grade after every prediction. Only the source and weighted rows have the same zero target label cost.

## Where probability weighting failed

Compared with source APTOS on identical images, coverage fell by 4.28 pp on Messidor-2 and 4.70 pp on DDR. The 90% target was met in one and zero of 30 splits respectively. The average absolute gap and shortfall **both increased in all 12 screened model–cohort pairs**. On the full samples, the primary probability-weighted model covered 82.3% and 55.4% compared with 87.7% and 60.9% for source APTOS.

| Weighted probabilities minus APTOS | Messidor-2 | DDR |
|---|---:|---:|
| Mean gap change, pp [split P10, P90] | +4.22 [+2.50, +6.03] | +4.70 [+2.61, +6.96] |
| Mean shortfall change, pp | +4.25 | +4.70 |
| Mean set size change | −0.41 | −0.20 |

These percentiles describe differences across overlapping splits. Images recur across splits, and patient linkage is unknown. Messidor-2 grade 4 coverage fell from 62.1% to 24.1% with only five unique grade 4 images after screening. On DDR, grade 1 coverage was 33.2%. Accepting only singletons agreeing with the original top grade retained 42.0% and 48.9% of predictions with exact-grade errors of 29.5% and 54.7%.

| Unlabeled images | Messidor-2 probability coverage | DDR probability coverage | Messidor-2 embedding sets with all grades | DDR embedding sets with all grades |
|---:|---:|---:|---:|---:|
| 20 | 81.8% | 54.8% | 99.7% | 88.8% |
| 50 | 82.2% | 55.3% | 99.9% | 94.3% |
| 100 | 82.0% | 55.4% | 100.0% | 96.3% |

## Why embedding coverage was so high

For each representation, a class-balanced logistic model distinguishes the 280 APTOS fit images from the unlabeled pool. Its estimated target-to-source odds weight the true-grade LAC scores of 280 separate APTOS calibration images. Following [Tibshirani et al.](https://arxiv.org/abs/1904.06019), the query contributes its own weight at infinity. Once its share exceeds 10% of the combined mass, no finite threshold can accumulate the required 90%. The prediction must include every grade.

| Cohort and representation | Domain AUROC | Effective calibration size / 280 | Mean query mass | Infinite threshold |
|---|---:|---:|---:|---:|
| Messidor-2 probabilities | 0.665 | 216.5 | 0.45% | 0% |
| Messidor-2 embeddings | >0.999 | 19.6 | 94.1% | 100.0% |
| Messidor-2 embeddings, clipped | >0.999 | 233.7 | 24.7% | 99.7% |
| DDR probabilities | 0.653 | 230.6 | 0.47% | 0% |
| DDR embeddings | 0.998 | 21.2 | 82.4% | 96.3% |
| DDR embeddings, clipped | 0.998 | 130.4 | 20.7% | 93.1% |

Domain AUROC measures how well the classifier separates datasets on held-out features. Near-perfect separation raises concerns about overlap. It does not establish accurate density ratios. Effective size equals the square of the sum of calibration weights divided by the sum of squared weights. Clipping ratios to [0.1, 10] increased effective size but left almost all embedding-based sets uninformative. Clipping the probability ratios left pooled coverage unchanged on both primary samples.

The covariate-shift interpretation requires adequate support and a stable conditional grade distribution given the chosen features. Neither assumption is established here. Estimated ratios, prior model selection and grade-balanced DDR sampling also limit interpretation. These experiments provide no clinical coverage guarantee. The domain discriminator has not been validated as a detector of unsupported inputs.

## Reproduce

First complete the [SemiCP setup](semi-conformal.md#reproduce). Then run

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_weighted
python -m modules.diabetic_retinopathy.evaluation.plot_weighted
python -m pytest -q
```

The comparison checks calibration group fingerprints, unit-weight equivalence and prior results. Tests include a synthetic two-stratum example with known ratios. The plot uses only the summary CSV. Rates in the files are fractions. Blank diagnostics indicate an unweighted method. The 8,400 primary rows are split-level aggregates. No target grades enter weight estimation, and no evaluation features enter the fitted scaler or classifier. All 697 APTOS test images remain reserved. Serving is unchanged.

See [data provenance](multisource.md#data-and-controls) for the third-party Messidor-2 grades and DDR sampling. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
