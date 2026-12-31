# Severe-case rescue and risk-aware expert routing

**Keep the previous constrained queue.** None of 25 source combinations reduced the severe miss rate. The selected policy preserved every reference decision. More aggressive rescue recovered some severe cases, but its additional overcalls exceeded the research limit. No change was made to the demo or serving models.

[Protocol and supplemental plan](severe-rescue-protocol.md) · [Source policy](../reports/severe_rescue/policy.json) · [Comparison](../reports/severe_rescue/comparison.json) · [510 aggregate runs](../reports/severe_rescue/runs.csv)

![Miss and overcall changes at matched capacity](../reports/severe_rescue/comparison.png)

## Why a new queue has limited room

A severe miss assigns grade 0–2 to a patient whose worse eye is grade 3–4. When both graders miss the same patient, no assignment between them can recover the case. The table uses mean counts per run across five paired seeds. Shared misses are counted within each seed before averaging. The final column is an upper bound on the number of baseline misses that a change in routing could recover, even with perfect information.

| Development screen | Patients | Severe | Referred | Reference misses | Missed by both | Potentially recoverable by routing |
|---|---:|---:|---:|---:|---:|---:|
| EyePACS | 2,288 | 121 | 458 | 22.4 | 21.6 | 0.8 |
| Tianjin | 500 | 7 | 100 | 4.0 | 4.0 | 0.0 |
| ODIR | 1,485 | 82 | 297 | 21.8 | 19.2 | 2.6 |

The upper bound ignores displacement costs. It explains why a more accurate prediction of expert disagreement alone can still be a poor routing objective. Sending a patient who would have been correctly flagged by Atto can lose a severe case if DINOv3 downgrades it.

## Matched comparisons

Each cell gives the **severe miss rate / overcall rate**, in percent. Overcalls assign grades 3–4 to patients with reference grades 0–2. The queue always sends ceil(20%) to DINOv3. The last two controls use different capacities.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Constrained and selected | 18.51 / 21.73 | 57.14 / 7.30 | 26.59 / 13.53 |
| DRO | 18.18 / 23.42 | 57.14 / 8.15 | 25.37 / 14.64 |
| Confidence | 21.98 / 19.80 | 60.00 / 5.56 | 30.49 / 11.00 |
| Direct | 18.35 / 23.41 | 57.14 / 7.67 | 25.61 / 14.23 |
| Severe head queue | 18.02 / 24.29 | 57.14 / 8.64 | 24.88 / 15.32 |
| Miss-risk queue | 18.35 / 23.92 | 57.14 / 8.60 | 23.41 / 15.27 |
| Predicted disagreement | 26.61 / 14.27 | 60.00 / 3.08 | 34.63 / 7.43 |
| Net-benefit queue | 18.02 / 24.13 | 57.14 / 8.64 | 24.39 / 15.44 |
| 50% routing blend | 18.18 / 23.86 | 57.14 / 8.56 | 24.88 / 15.24 |
| Promotion at 0.50 | 18.51 / 21.76 | 57.14 / 7.30 | 26.59 / 13.66 |
| Promotion at 0.20 | 15.70 / 24.32 | 54.29 / 9.17 | 22.20 / 18.33 |
| Blend + promotion at 0.20 | 16.69 / 25.54 | 54.29 / 9.70 | 21.71 / 18.57 |
| Atto alone (0%) | 21.49 / 23.19 | 57.14 / 8.52 | 29.51 / 14.27 |
| DINOv3 alone (100%) | 41.49 / 6.04 | 62.86 / 0.61 | 40.00 / 5.25 |

The previous [agreement](risk-cascade.md) and [asymmetric](asymmetric-cascade.md) gates preserve the constrained severe boundary. At 200 local labels the asymmetric policy had historical costs of 0.7669, 0.7450 and 0.7820. The combined rescue variant cost 0.7831, 0.7628 and 0.7911 versus constrained costs of 0.7781, 0.7624 and 0.7902. The old gates average over additional local fits and have a different label budget. Their archived results provide context only. We reproduced all 60 constrained and DRO confusion matrices directly.

## What changed with active rescue?

The following supplemental comparisons use the same patients in each bootstrap draw. Entries give changes in percentage points relative to constrained referral with paired 95% percentile intervals. A negative miss change is favorable. The research limit permits an overcall increase of at most two points.

| Screen | Promotion only, misses | Combined, misses | Combined, overcalls |
|---|---:|---:|---:|
| EyePACS | −2.81 [−4.96, −1.16] | −1.82 [−3.31, −0.83] | +3.81 [3.38, 4.28] |
| Tianjin | −2.86 [−8.57, 0.00] | −2.86 [−8.57, 0.00] | +2.39 [1.66, 3.29] |
| ODIR | −4.39 [−7.80, −2.20] | −4.88 [−8.05, −2.44] | +5.05 [4.30, 5.80] |

The combined variant recovered 2.2, 0.2 and 4.0 severe cases per run with zero new severe misses, while creating 82.8, 11.8 and 70.8 gross new overcalls. It removed 0.2, 0 and 0 existing overcalls. Tianjin's small mean improvement comes from one rescue across five runs on seven severe patients. Its severe-to-zero rate increased from zero to 2.86%. The combined policy also increased the [asymmetric loss](asymmetric-cascade-protocol.md) at every site.

In overlapping strict screens, combined miss rates changed from 17.78% to 15.87% on EyePACS, remained zero on the single severe Tianjin patient and fell from 27.21% to 23.61% on ODIR. Additional overcalls exceeded two points on all three. The fixed routing blend alone showed a smaller ODIR signal on the main screen (−1.71 points [−3.66, −0.49], overcalls +1.71 points). Its strict-screen miss interval reached zero and cost increased.

The miss-risk queue recovered all 2.6 potentially recoverable ODIR misses on average without adding any new misses. Its difference was −3.17 points [−5.85, −0.98]. Mean overcalls increased by 1.74 points [1.31, 2.20], with the upper endpoint beyond the allowance. On strict ODIR the miss rate still fell by 2.62 points, but the severe-to-zero rate rose by 0.33 points. There was no comparable benefit on the other two sites. We extended the paired intervals to all matched queues after the initial analysis and reproduced the original estimates. These comparisons cannot select a new policy.

## Design and limitations

- Each training example uses both eyes for one field of a DeepDRiD patient. The 200 patients include 64 severe cases. Keep the two field simulations of a patient in the same fold. A logistic head estimates severity from the bilateral mean of frozen 320-dimensional Atto embeddings. Combine held-out head scores with [eye and patient features](disagreement.md) and the gap from Atto's severe probability.
- For each seed, estimate severity separately for low and high student calls and predict the probability that DINOv3 crosses the severe boundary. Multiply severity by crossing probability, with a negative sign for high calls. This is a heuristic approximation to joint risk. Average it with a ridge estimate of signed miss reduction trained on paired out-of-fold answers. Scale this score and the historical priority by source standard deviations before blending. At inference the queue uses Atto information alone. Cached expert answers for everyone support retrospective replay and the shared-error audit.
- The source grid uses cross-fitted components and the existing source-trained reference. Upstream folds overlap across stacking stages, and the reference has already been optimized on these patients. The 14.22% source miss rate is a training statistic. Three settings met the constraints and all produced the same aggregate training outcomes. Tie-breaking retained the unmodified policy for joint selection and both restricted selections. The primary paired differences are exactly zero by construction.
- A promotion replaces a retained low call with the more probable of Atto grades 3 and 4. The 0.20 threshold and active blend were locked after source selection and before external scoring. These are exploratory diagnostics. No target calibration was used. The fixed threshold has no guaranteed interpretation under distribution shift.
- All intervals use 2,000 paired within-grade resamples of patients with reranking, then average across the same five seeds. They condition on the fitted systems and grade counts, with no adjustment for multiple comparisons. Rates are especially unstable for Tianjin. [ODIR labels](dro-defer.md#new-external-data) are keyword proxies. The screens have informed earlier experiments. The [separate EyePACS cohorts](severe-validation.md) and reserved APTOS test outcomes were excluded. This analysis cannot establish clinical safety.

## Reproduce

Complete the [frozen referral setup](dro-defer.md#reproduce) and retain the previous grade-zero and cascade reports. The first two commands require local feature banks, cross-fitted source predictions and frozen weights. The figure and report audit use only committed aggregates.

```bash
python -m modules.diabetic_retinopathy.training.severe_rescue
python -m modules.diabetic_retinopathy.evaluation.compare_rescue
python -m modules.diabetic_retinopathy.evaluation.plot_severe_rescue
python -m pytest -q tests/test_severe_rescue.py tests/test_compare_rescue.py tests/test_severe_rescue_reports.py
```
