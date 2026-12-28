# Adaptive conformal prediction and target-site recalibration

**Local labels recovered much of the missing coverage on DDR, at the cost of wider prediction sets.** With 50 local calibration images, coverage rose from 60.1% to 90.2%. The average set grew from 1.83 to 3.26 of five grades. Only 6.1% of predictions were singletons agreeing with the classifier. The grade classifier itself stayed frozen.

[Prespecified protocol](adaptive-conformal-protocol.md) · [All six ensembles](../reports/adaptive_conformal/summary.csv) · [Primary split counts](../reports/adaptive_conformal/primary_splits.csv) · [Previous benchmark](conformal-risk.md)

![Coverage distributions and mean prediction set sizes across calibration budgets and online methods](../reports/adaptive_conformal/comparison.png)

## How we compared methods

The earlier benchmark transferred APTOS thresholds to entire external cohorts. Here we recomputed those baselines on the **same evaluation images** as each local strategy. Each sample used 30 random permutations. We set aside 100 images and used nested prefixes for calibration. The remaining 116 Messidor-2 or 115 DDR images formed the evaluation stream. No unused calibration images entered evaluation.

The primary analysis excludes all perceptual overlap candidates from both calibration and evaluation. This leaves 216 and 215 images, respectively. The two datasets serve as site proxies. We lack patient identifiers for grouped splitting and timestamps for reconstructing real streams. These are retrospective experiments on previously studied samples. Splits overlap and their percentiles describe variation, without independent-trial or clinical guarantees.

All tables show the prespecified static DINOv3 source GroupDRO ensemble using the mean of five heads. Coverage measures how often the set includes the reference grade. Size counts candidate grades. Rates pool the relevant numerators and denominators across splits.

## How many local labels helped?

| LAC calibration | Messidor-2 coverage | Split P10–P90 | Mean size | DDR coverage | Split P10–P90 | Mean size |
|---|---:|---:|---:|---:|---:|---:|
| APTOS | 86.3% | 83.6–88.8% | 2.11 | 60.1% | 56.5–64.3% | 1.83 |
| 10 local | 91.4% | 82.9–99.2% | 2.63 | 89.3% | 78.2–99.1% | 3.31 |
| 25 local | 91.7% | 83.6–97.6% | 2.55 | 93.6% | 88.5–98.3% | 3.53 |
| 50 local | 89.6% | 83.6–94.9% | 2.33 | 90.2% | 85.0–95.7% | 3.26 |
| 100 local | 89.9% | 85.3–94.8% | 2.35 | 90.5% | 85.2–95.7% | 3.27 |

Compared with APTOS, the 50-label policy improved coverage in 22/30 Messidor-2 splits and 30/30 DDR splits. The mean paired gains were **3.28 and 30.09 percentage points**, with 10th–90th percentiles of −1.03 to +7.76 and +22.61 to +35.04 points. Only 16 and 15 splits respectively reached 90%. Doubling the calibration budget changed the pooled coverage by less than 0.3 points on each sample. These results do not identify a universally sufficient sample size.

With 50 labels, APS gave 89.1% and 90.5% coverage with mean sizes 2.30 and 3.21. Ordinal intervals gave 88.8% and 90.7% with sizes 2.38 and 3.28. Grade-conditional Mondrian reached 93.5% and 93.6%, but included all five grades on 56.4% of Messidor-2 images. With fewer than nine calibration examples in a grade, the finite-sample 90% rule always includes that grade.

## How much did adaptive feedback add?

The rolling baseline replaces the oldest of 50 LAC scores with each newly revealed score. [Adaptive conformal inference (ACI)](https://arxiv.org/abs/2106.00170) also updates the tolerated miss rate using earlier prediction errors. Both start with 50 local labels and assume feedback for every image, including referrals. A delay of one makes each reference grade available for the next prediction. A delay of ten makes it available ten positions later. Fixed methods use no evaluation feedback.

| Policy | Messidor-2 coverage | Mean worst 30 | DDR coverage | Mean worst 30 |
|---|---:|---:|---:|---:|
| Fixed local, 50 | 89.60% | 81.6% | 90.23% | 82.9% |
| Rolling, delay 1 | 90.43% | 81.2% | 89.91% | 81.2% |
| ACI, delay 1 | 90.49% | 81.7% | 90.20% | 82.0% |
| Rolling, delay 10 | 90.20% | 80.1% | 89.88% | 79.9% |
| ACI, delay 10 | 90.46% | 79.4% | 90.23% | 80.4% |

Mean worst 30 averages the lowest coverage in any 30 consecutive images of each stream. Immediate ACI improved mean coverage over immediate rolling by **0.06 and 0.29 points**. The paired P10–P90 ranges were −0.86 to +1.72 and −1.74 to +1.74 points. ACI narrowed the spread in coverage to 89.6–92.2% and 89.6–91.3%, but still fell short of 90% in 10 and 14 streams. On DDR it returned all five grades for 24.7% of images. Grade-specific gaps remained, including just 66.3% coverage for Messidor-2 grade 1 and 80.9% for DDR grade 2.

## Did referral policies improve?

For the confidence rules, the target is at most 20% wrong among accepted grades. For conformal risk control (CRC), the target is at most 10% of all severe cases kept with a grade below 3. These denominators answer different questions.

| Policy | Messidor-2 retained | Error among retained | Severe misses | DDR retained | Error among retained | Severe misses |
|---|---:|---:|---:|---:|---:|---:|
| All predictions | 100% | 36.3% | 7.7% | 100% | 64.6% | 50.7% |
| Prior nominal 80% confidence | 65.9% | 29.8% | 0% | 82.3% | 59.9% | 33.4% |
| APTOS confidence | 17.0% | 19.5% | 0% | 37.9% | 50.9% | 7.3% |
| Local confidence, 100 | 0% | Undefined | 0% | 0% | Undefined | 0% |
| APTOS CRC | 88.2% | 37.4% | 0% | 88.3% | 60.8% | 26.8% |
| Local CRC, 50 | 8.0% | 54.7% | 0% | 70.1% | 55.1% | 8.6% |
| Local CRC, 100 | 14.0% | 46.3% | 0% | 74.3% | 56.0% | 9.8% |

No local confidence cutoff passed the [previous conservative bound](conformal-protocol.md) in any primary split at any tested budget. All cases went to simulated review. This says nothing about the accuracy of a reviewer.

On DDR, 50 local labels reduced severe misses by 18.2 points relative to source CRC, while increasing referrals from 11.7% to 29.9%. Messidor-2 had only 13 severe images after screening. Every split with 50 labels and 28 of 30 splits with 100 labels had fewer than nine severe calibration images. CRC then kept only high predictions. This explains why zero misses can coincide with very low retention.

## Robustness and reproduction

On the full samples, source LAC, 50-label LAC and immediate ACI covered 87.7%, 91.0% and 90.2% on Messidor-2 and 60.9%, 91.7% and 90.0% on DDR. Across all six screened ensembles, immediate ACI coverage ranged from 90.5% to 90.8% on Messidor-2 and 90.0% to 90.3% on DDR. DDR mean sizes ranged from 3.19 to 4.24 grades. Similar coverage can come with very different usefulness.

Follow the [previous reproduction steps](conformal-risk.md#reproduce), then run

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_adaptive
python -m modules.diabetic_retinopathy.evaluation.plot_adaptive
python -m pytest -q
```

The comparison verifies source locks, target audits and all previous static results. The summary contains 864 rows across two cohorts, two screens, six ensembles and 36 policies. In this CSV, `coverage` is set inclusion and `retention` is acceptance. For sets, acceptance requires a singleton agreeing with the original argmax. Zero local labels indicate a source or uncalibrated baseline. Blank cells indicate undefined or inapplicable metrics. The 4,320 primary split rows allow reconstruction without images. The plot reads the summary alone.

All 697 APTOS test images remain reserved. Serving is unchanged. See [data provenance](multisource.md#data-and-controls) for the third-party Messidor-2 grades, grade-balanced DDR sampling and overlap screening. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
