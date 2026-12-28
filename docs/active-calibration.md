# Active learning for calibration

**Twenty actively chosen grades did not replace 50 random grades in this experiment.** Across six frozen ensembles and two screened cohorts, none of the 12 comparisons matched or improved on random 50 in both average distance from 90% coverage and mean prediction set size. The same result held with 10 active labels, with random 100 as the comparator, and when including all images.

[Protocol](active-calibration-protocol.md) · [672 results](../reports/active_calibration/summary.csv) · [144 paired comparisons](../reports/active_calibration/paired.csv) · [Primary split counts](../reports/active_calibration/primary_splits.csv)

![Mean absolute deviation from 90% coverage and mean set size on screened Messidor-2 and DDR](../reports/active_calibration/comparison.png)

## What an average near 90% can hide

The primary static DINOv3 source GroupDRO ensemble achieved 90.9% coverage on Messidor-2 and 91.1% on DDR with 20 active queries. Yet it reached 90% in only **18 and 19 of 30 splits**. Its 10th–90th split percentiles were 83.6–97.5% and 84.3–96.6%. For each split, we measured the absolute difference between the fraction of images whose reference grade was included and the 90% target. Averaging this gap in percentage points (pp) prevents high and low coverage from cancelling.

| Policy | Messidor-2 coverage | Gap (pp) | Mean grades | DDR coverage | Gap (pp) | Mean grades |
|---|---:|---:|---:|---:|---:|---:|
| Source APTOS | 86.3% | 3.77 | 2.11 | 60.1% | 29.86 | 1.83 |
| Random 10 | 91.4% | 7.09 | 2.63 | 89.3% | 7.74 | 3.31 |
| Active 10 | 90.1% | 7.06 | 2.50 | 90.6% | 8.20 | 3.42 |
| Random 20 | 90.7% | 5.30 | 2.45 | 91.1% | 6.09 | 3.32 |
| Active 20 | 90.9% | 5.48 | 2.49 | 91.1% | 4.64 | 3.33 |
| Random 50 | 89.6% | 3.94 | 2.33 | 90.2% | 3.80 | 3.26 |
| Random 100 | 89.9% | 3.14 | 2.35 | 90.5% | 3.01 | 3.27 |
| Rolling 50 + feedback | 90.4% | 1.29 | 2.38 | 89.9% | 1.22 | 3.23 |
| ACI 50 + feedback | 90.5% | 0.95 | 2.42 | 90.2% | 0.78 | 3.26 |

Rolling and adaptive conformal inference (ACI) receive the reference grade after each prediction. Only the initial 50 labels appear in their budget column. The fixed policies receive no evaluation feedback. See the [online comparison](adaptive-conformal.md) for delayed feedback.

### Paired differences

These differences subtract the random result from the active result within each split. Negative numbers favor active for that metric. Brackets give the 10th and 90th percentiles of differences. These describe sensitivity to the split. They are not confidence intervals.

| Active 20 versus | Messidor-2 gap (pp) | Change in size | DDR gap (pp) | Change in size |
|---|---:|---:|---:|---:|
| Random 20 | +0.18 [−2.93, +5.41] | +0.039 | −1.45 [−8.00, +4.52] | +0.004 |
| Random 50 | +1.53 [−4.33, +6.12] | +0.159 | +0.84 [−0.96, +2.78] | +0.070 |
| Random 100 | +2.33 [−2.45, +7.16] | +0.144 | +1.62 [0.00, +4.35] | +0.063 |

At equal cost, active 20 improved the DDR gap with a similar average size. That gain shrank to 0.11 pp on the full DDR sample. Across the 12 screened comparisons, active 20 met both criteria against random 20 in three. With a budget of 50, random calibration remains the stronger reference for this study.

## Which images did the policies request?

All policies can inspect predictions on 100 images. Random takes the next available image. Entropy selects the most uncertain distributions. Diversity spreads selections across the five-dimensional prediction vectors. Stratified random cycles through confidence quintiles. The active heuristic pays for five pilot grades, one per quintile. It then uses each newly revealed grade to choose the next quintile, favoring groups where an extra observation may reduce uncertainty about the upper tail of the LAC score distribution. Each group's queried examples share one fifth of the final weight. The unweighted control reuses the same queries.

| 20-label policy | Messidor-2 coverage | Gap (pp) | Mean severe labels | DDR coverage | Gap (pp) | Mean severe labels |
|---|---:|---:|---:|---:|---:|---:|
| Random | 90.7% | 5.30 | 1.53 | 91.1% | 6.09 | 8.13 |
| Entropy | 82.9% | 7.22 | 1.20 | 77.8% | 12.20 | 15.17 |
| Diversity | 88.0% | 4.51 | 3.73 | 85.9% | 9.39 | 12.80 |
| Stratified random | 91.3% | 5.36 | 1.37 | 92.1% | 4.96 | 8.57 |
| Active, unweighted | 91.8% | 5.83 | 1.37 | 93.0% | 5.30 | 8.27 |
| Active, weighted | 90.9% | 5.48 | 1.37 | 91.1% | 4.64 | 8.27 |

Entropy found many grade 3–4 images in DDR, but its sets missed the coverage target in all 30 splits. An acquisition strategy for finding rare grades may be a poor choice for population calibration. The weighted active rule reduced the average gap relative to its unweighted control on both cohorts.

Set coverage also leaves important errors hidden. Under active 20 on DDR, 26.3% of sets included all five grades. Only 5.5% were singletons agreeing with the top prediction and 52.9% of those accepted grades were wrong. On Messidor-2, coverage for grade 1 alone was 71.2%. These results do not establish clinical reliability.

## Scope and reproduction

We reused the [earlier image-level partitions](adaptive-conformal-protocol.md) and five-head predictions. Each screened split excludes perceptual overlap candidates and keeps 116 Messidor-2 or 115 DDR images outside the pool. The 30 splits overlap. Patient linkage is unknown. Prior work explored both datasets. Selecting labels can change the score distribution, and the weighting heuristic does not establish exchangeability or guaranteed coverage. The empirical comparison is descriptive. All 697 APTOS test images remain reserved. Serving and classifier weights are unchanged.

First complete the [adaptive study](adaptive-conformal.md#reproduce), then run

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_active
python -m modules.diabetic_retinopathy.evaluation.plot_active
python -m pytest -q
```

The comparison verifies model outputs and matches the previous source, random 10/25/50/100 and immediate online controls across all ensembles. The figure reads only the summary CSV. Coverage, errors, gaps and paired gap differences in the files use fractions. Set size counts grades. The primary file stores aggregate counts for each split and policy, without image identifiers. See [data provenance](multisource.md#data-and-controls) for the balanced DDR sample and third-party Messidor-2 labels. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
