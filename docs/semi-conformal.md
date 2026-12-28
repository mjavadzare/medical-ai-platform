# Semi-supervised conformal prediction

**Adding 80 unlabeled predictions to 20 random labels widened the gap from the 90% coverage target on both screened cohorts.** SemiCP reduced the average number of grades per image by 0.13 on Messidor-2 and 0.03 on DDR. The corresponding loss in coverage was 2.1 and 2.0 percentage points. For this model and budget, we would keep the labeled-only calibration.

[Protocol](semi-conformal-protocol.md) · [1,392 results](../reports/semi_conformal/summary.csv) · [456 paired comparisons](../reports/semi_conformal/paired.csv) · [Primary split counts](../reports/semi_conformal/primary_splits.csv)

![SemiCP and controls compared by coverage gap, pooled coverage and average prediction set size](../reports/semi_conformal/comparison.png)

## Main comparison

The primary model is the frozen DINOv3 source GroupDRO ensemble. Each of 30 random splits reserves a 100-image calibration pool. All methods in a split use the same evaluation images, 116 for screened Messidor-2 and 115 for screened DDR. The semi-supervised methods see the same first 20 grades as random 20. The active method chooses its 20 from the pool. The previous ACI method starts with 50 and gets another grade after every prediction.

Coverage is the fraction of images whose predicted set contains the reference grade. The gap is the mean absolute distance of each split's coverage from 90%, in percentage points (pp). Shortfall counts only the distance below 90%, assigning zero to splits above target. Set size counts candidate grades out of five.

| Policy | Messidor-2 coverage | Gap (pp) | Size | DDR coverage | Gap (pp) | Size |
|---|---:|---:|---:|---:|---:|---:|
| APTOS only | 86.3% | 3.77 | 2.11 | 60.1% | 29.86 | 1.83 |
| Random 20 | 90.7% | 5.30 | 2.45 | 91.1% | 6.09 | 3.32 |
| Active 20 | 90.9% | 5.48 | 2.49 | 91.1% | 4.64 | 3.33 |
| SemiCP, 20 + 80 | 88.6% | 6.14 | 2.32 | 89.1% | 6.61 | 3.29 |
| Five neighbors, 20 + 80 | 88.8% | 5.51 | 2.29 | 94.4% | 7.74 | 3.90 |
| Soft correction, 20 + 80 | 89.4% | 5.57 | 2.34 | 91.1% | 6.09 | 3.32 |
| Hard pseudo-labels, 20 + 80 | 65.1% | 24.89 | 1.05 | 52.1% | 37.86 | 1.53 |
| Random 50 | 89.6% | 3.94 | 2.33 | 90.2% | 3.80 | 3.26 |
| Random 100 | 89.9% | 3.14 | 2.35 | 90.5% | 3.01 | 3.27 |
| ACI with feedback | 90.5% | 0.95 | 2.42 | 90.2% | 0.78 | 3.26 |

SemiCP reached 90% on 14/30 Messidor-2 and 16/30 DDR splits, compared with 17/30 and 20/30 for random 20. Its mean shortfall was 3.75 and 3.74 pp, up from 2.28 and 2.49 pp. On Messidor-2 it covered 62.6% of grade 1 images. On DDR it covered 81.2% of grade 2 images. Matching the original top grade with a singleton would accept 25.8% and 8.4% of predictions respectively. Among these, 28.1% and 50.9% were wrong.

### Paired differences

The table subtracts each comparator from SemiCP with 20 labeled and 80 unlabeled images within the same split. Negative differences favor SemiCP. Brackets give the 10th and 90th percentiles of the differences across overlapping splits. They describe variation across splits.

| Comparator | Messidor-2 gap (pp) | Size change | DDR gap (pp) | Size change |
|---|---:|---:|---:|---:|
| Random 20 | +0.84 [−3.55, +5.41] | −0.131 | +0.52 [−6.17, +5.30] | −0.032 |
| Active 20 | +0.67 [−2.76, +5.26] | −0.170 | +1.97 [−4.52, +11.39] | −0.037 |
| Random 50 | +2.20 [−3.52, +7.69] | −0.010 | +2.81 [−3.48, +9.04] | +0.034 |
| Random 100 | +3.00 [−1.72, +6.29] | −0.026 | +3.59 [−1.91, +12.26] | +0.027 |

Across six ensembles and both screened cohorts, SemiCP matched or improved on random 20 for both gap and set size in one of 12 comparisons. That comparison had a 0.74 pp larger shortfall. None met both criteria against random 50 or random 100. Including all images gave zero of 12 against random 20. On full DDR, the primary model reached 91.7% coverage but its gap was 6.33 pp, compared with 5.44 pp for random 20.

## Does a larger unlabeled sample help?

The same 20 labels are retained throughout. Each larger pool extends the preceding one. No unused pool rows enter evaluation.

| Unlabeled images | Messidor-2 coverage | Gap (pp) | Shortfall (pp) | DDR coverage | Gap (pp) | Shortfall (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 90.7% | 5.30 | 2.28 | 91.1% | 6.09 | 2.49 |
| 20 | 88.2% | 5.28 | 3.53 | 89.4% | 6.64 | 3.59 |
| 40 | 88.6% | 5.49 | 3.42 | 89.7% | 6.78 | 3.54 |
| 80 | 88.6% | 6.14 | 3.75 | 89.1% | 6.61 | 3.74 |

The labeled-only rank control selected the 19th score among the same 20 labels for all three augmented pool sizes, exactly reproducing random 20. The observed changes came from the estimated scores. The five-neighbor variant increased pooled DDR coverage, but returned all five grades for 51.4% of images. Directly assuming the most likely prediction was correct produced undercoverage on every split of both cohorts.

## Methods and limitations

We followed [Zhou et al.](https://arxiv.org/abs/2505.21147) for SemiCP. The LAC score is one minus the predicted probability of a grade. For each unlabeled image, we find the labeled image with the closest top-grade score and transfer its observed score error. We pool these adjusted estimates with the true labeled scores. A donor may contribute repeatedly. The five-neighbor variant shares the weight of an unlabeled image among five such donors. The exploratory soft correction uses predicted grade probabilities and the average labeled correction to the score distribution, inspired by [prediction-powered inference](https://arxiv.org/abs/2301.09633). See the [protocol](semi-conformal-protocol.md) for the exact rules.

These are previously studied external samples. The screened analysis removes perceptual overlap candidates from both calibration and evaluation. Patient linkage is unknown and images recur across splits. Imputations share donors and cannot be counted as independent reference grades. The results provide no clinical or external coverage guarantee. The 697 APTOS test images remain reserved. Classifier weights and serving are unchanged.

## Reproduce

Follow the [active calibration steps](active-calibration.md#reproduce) first. Then run

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_semi_conformal
python -m modules.diabetic_retinopathy.evaluation.plot_semi_conformal
python -m pytest -q
```

The runner checks all 672 prior rows before writing its tables. The 6,960 primary rows contain split counts without image identifiers. Rates and gaps are fractions in the CSV files. The unlabeled column gives the number of additional pool images available to each policy, including unused labels hidden during active selection. The rank control uses only their count. The delay column distinguishes online feedback. The plot needs only the summary CSV.

See [data provenance](multisource.md#data-and-controls) for grade-balanced DDR sampling and third-party Messidor-2 grading. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
