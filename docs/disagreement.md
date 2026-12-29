# Does disagreement identify patients who benefit from referral?

**Keep direct severity referral as the research reference.** With 20 referral slots, the full disagreement-aware router missed 7.2 of 30 severe patients on average, compared with 6.0 under direct referral. The primary change in weighted cost was +0.068 per patient (paired 95% interval −0.038 to +0.132). The evidence is inconclusive. No serving behavior changed.

[Locked design](disagreement-protocol.md) · [Fold audit](../reports/disagreement/crossfit.json) · [Router coefficients](../reports/disagreement/routers.json) · [All 45 runs](../reports/disagreement/runs.csv) · [Paired results](../reports/disagreement/comparison.json)

![Paired cost and severe miss differences across three comparisons with bootstrap intervals](../reports/disagreement/comparison.png)

## What changed in the queue?

In the [previous consistency study](hierarchy.md), reducing disagreements did not reduce severe undercalls. Here we held both grading models fixed and changed who received a second model prediction. A conflict means the higher predicted eye grade and the patient prediction lie on opposite sides of grade 3.

- **The full router changed 6.6 of 20 slots** relative to direct referral. In a post hoc accounting, the removed referrals had saved 4.4 cost units in total. Their replacements added 2.4 units compared with retaining Atto on those patients. Together these explain the 6.8 extra units per 100 patients.
- **Atto alone missed 9.2 severe patients.** Direct referral repaired 3.8 of these misses and introduced 0.6 new ones. The full router repaired 2.8 and introduced 0.8. The net difference was +1.2 misses per 100 patients (95% interval −1.0 to +2.6). For the 45 patients with unequal true eye grades, misses rose from 5.6 to 6.6.
- **Prioritizing every boundary conflict** sent all eight initial conflicts to DINOv3 on average. After referral, four conflicts remained across the cohort. Both predictions agreed on the wrong side of the boundary for 9.4 patients, compared with 8.2 under direct referral. A disagreement alone cannot tell us which model will be right.

## Matched comparison

Each row uses 20 of 100 patients, or 80 of 400 fields, for DINOv3 inference. Counts and rates average five matched seeds. The true patient grade is the maximum of the two eye grades. A miss is a true grade 3–4 predicted below 3. An overcall is the reverse. Cost per patient equals the grade error rate plus four times the fraction of all patients missed at this boundary. This weight is an experimental choice.

| Referral policy | Cost | Misses / 30 | Overcalls / 70 | Grade error | Patient MAE | Conflicts / 100 |
|---|---:|---:|---:|---:|---:|---:|
| Low confidence | 0.634 | 8.2 | 5.0 | 30.6% | 0.376 | 7.4 |
| **Direct severity** | **0.530** | **6.0** | **5.8** | **29.0%** | **0.352** | **7.0** |
| All boundary conflicts first | 0.576 | 7.0 | 4.8 | 29.6% | 0.358 | 4.0 |
| Severe eye with nonsevere patient first | 0.540 | 6.2 | 5.8 | 29.2% | 0.360 | 6.6 |
| Learned, patient only | 0.514 | 5.4 | 6.2 | 29.8% | 0.370 | 8.4 |
| Learned, patient and eye summaries | 0.522 | 5.6 | 6.0 | 29.8% | 0.372 | 8.8 |
| **Learned, full disagreement features** | **0.598** | **7.2** | **5.4** | **31.0%** | **0.382** | **6.2** |
| Prior mass loss 0.5 with direct referral | 0.594 | 7.2 | 5.0 | 30.6% | 0.368 | 6.0 |
| Prior joint MAP after direct referral | 0.540 | 6.4 | 4.6 | 28.4% | 0.332 | 0.0 |

The last two rows come from the [earlier study](../reports/hierarchy/comparison.json) and change the trained heads or final decoding. The two standalone controls have different workloads. Atto alone cost 0.682 with 9.2 misses. DINOv3 on all patients cost 0.670 with 7.6 misses. Historical outcomes for both standalone models, confidence and direct referral matched exactly across all 20 corresponding seed rows. The earlier [image-level deferral study](severity-defer.md) used a different referral unit.

## What did explicit disagreement add?

Against the learned router with eye summaries, adding seven discrepancy features changed cost by +0.076 (−0.004 to +0.134) and misses by +1.6 per 100 (0.0 to +2.8). Signed gaps are linear combinations of existing features, so adding them can also change effective ridge regularization. This contrast assesses the feature set as a whole.

The patient-only arm had the lowest observed cost. Its **post hoc** paired difference from direct referral was −0.016 (−0.102 to +0.064). It missed 0.6 fewer severe patients on average but made more overcalls and had higher MAE. The apparent advantage needs confirmation on new patients.

## Training and limitations

We used 200 screened [DeepDRiD training patients](multiview.md). Five patient folds, two frozen encoders and five seeds gave 50 joint head fits. Each patient's four fields stayed together. Normalization and training excluded the held-out fold. Per seed, we fit three standardized ridge regressions to the observed out-of-fold cost of Atto minus the cost of DINOv3. Across the five seeds, switching to DINOv3 lowered training cost for 30.2 patients and raised it for 22.4 on average. The remaining training targets were zero.

At evaluation we restored the original heads trained on all 200 patients. Only Atto outputs determine referral. Direct priority adds four times the probability of grades 3–4 to one minus maximum probability when the predicted grade is below 3. The learned policies rank predicted gain. All policies fill the queue, even if some estimated gains are negative. DINOv3 replaces all three predictions on referral. The workload is simulated from cached features and gives no estimate of real-time latency or human review outcomes.

The same 100 validation patients informed earlier work. We resampled whole patients 2,000 times, shared draws across seeds and policies, reranked within each draw and took percentile intervals conditional on these fits. The five repetitions are training seeds. Count differences in JSON use the entire cohort as denominator. Secondary comparisons are unadjusted. This exploratory study leaves the 697 reserved APTOS test images untouched.

## Reproduce

Complete the [multi-view setup](multiview.md#limits-and-reproduction) and retain the original caches and joint heads. The prior hierarchy CSV is tracked. Fold predictions remain local. The plot needs only the aggregate comparison JSON.

```bash
python -m modules.diabetic_retinopathy.training.defer_oof
python -m modules.diabetic_retinopathy.training.disagreement
python -m modules.diabetic_retinopathy.evaluation.compare_disagreement
python -m modules.diabetic_retinopathy.evaluation.plot_disagreement
python -m pytest -q
```
