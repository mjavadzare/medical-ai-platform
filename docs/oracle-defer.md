# Oracle referral and complementarity analysis

**Improving the graders is the priority on EyePACS and ODIR.** The two frozen graders both missed the exact grade in 61.55% and 60.70% of cases respectively. Even perfect selection between them at 20% referral would remove only 16.04% and 16.64% of the current weighted cost. Tianjin has a different problem. Most opportunities there involve grade zero, and a 20% workload leaves many of them out.

The oracle sees the true grade and both model predictions. It estimates a retrospective bound for the given pair of predictions. An inference system has no access to the true grade.

[Locked protocol](oracle-defer-protocol.md) · [Paired estimates](../reports/oracle_defer/comparison.json) · [Grade profiles](../reports/oracle_defer/profiles.csv) · [Oracle bounds](../reports/oracle_defer/bounds.csv) · [Queue outcomes](../reports/oracle_defer/queues.csv)

![Cost decomposition and exact-grade complementarity](../reports/oracle_defer/decomposition.png)

## How much could better selection recover?

The [protocol committed before analysis](https://github.com/mjavadzare/medical-ai-platform/commit/91ec0bc) uses joint risk KD with risk-constrained referral as the reference. Each patient receives one grade. The reference grade is the higher of the two eye grades. We charge one unit for an incorrect grade and four more for predicting below grade 3 in a patient with grade 3 or 4. Lower costs are better.

| Five-seed means | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Patients / severe / referred | 2,288 / 121 / 458 | 500 / 7 / 100 | 1,485 / 82 / 297 |
| Atto alone | 0.7892 | 0.8444 | 0.7992 |
| DINOv3 alone | 0.8490 | 0.4288 | 0.8234 |
| Risk-constrained policy at 20% | 0.7781 | 0.7624 | 0.7902 |
| Oracle at 20% | 0.6532 | 0.6444 | 0.6587 |
| **Routing gap (95% interval)** | **0.1248 (0.1155–0.1344)** | **0.1180 (0.1000–0.1332)** | **0.1314 (0.1187–0.1437)** |
| Cost with free choice (95% interval) | 0.6532 (0.6316–0.6751) | 0.3064 (0.2704–0.3408) | 0.6587 (0.6296–0.6878) |
| Additional cost from exact capacity | 0 | 0.3380 | 0 |
| Reference exact-grade error | 73.89% | 73.04% | 73.14% |
| Minimum exact-grade error at 20% | 61.55% | 61.24% | 60.70% |
| Minimum exact-grade error with free choice | 61.55% | 27.44% | 60.70% |

Three quantities sum to the reference cost before rounding.

- **Free choice** takes the lower loss for each patient. Its cost equals the fraction both graders get wrong plus four times the fraction of all patients both miss as severe. It accounts for 83.96%, 40.19% and 83.36% of reference cost in table order. Improved graders or a system that can produce a different grade could change this component.
- **Exact workload** adds the loss from leaving beneficial referrals out and any harm from filling extra slots. Only Tianjin paid a penalty at 20%, entirely from missed opportunities. It accounted for 44.33% of that site's cost.
- **Routing gap** is the remaining difference between the current policy and perfect selection at equal capacity. It accounts for 16.04%, 15.48% and 16.64% respectively. The bootstrap estimates uncertainty in the empirical bound. They cannot predict the gain of a future learned router.

A different denominator answers how much of the possible improvement **over Atto alone** the current router achieves. Divide the observed saving by the oracle saving at 20% using matched mean costs. The risk-constrained policy captures 8.17% on EyePACS, 41.00% on Tianjin and 6.42% on ODIR. The corresponding group DRO values are 4.18%, 38.80% and 5.85%.

## Where the models complement each other

Counts are means across five matched seeds. Both models can be wrong even when they predict different grades.

| Exact-grade outcome | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Both correct | 253.0 | 34.2 | 204.8 |
| Only Atto correct | 333.4 | 59.6 | 190.2 |
| Only DINOv3 correct | 293.4 | 269.0 | 188.6 |
| Same incorrect grade | 793.8 | 54.6 | 585.6 |
| Different incorrect grades | 614.4 | 82.6 | 315.8 |
| Both missed a severe case | 21.6 | 4.0 | 19.2 |
| Both overcalled a nonsevere case | 100.0 | 2.4 | 46.0 |

The last two rows are subsets of the errors above. Grade zero accounted for 78.6% of shared exact errors on EyePACS and 75.8% on ODIR. A sensible next experiment is to check grade-zero transfer while tracking severe sensitivity separately.

The following entries give the percentage **helped / harmed** by switching from Atto to DINOv3 within each reference grade, according to weighted cost. The remainder had equal cost. These are retrospective groups and cannot be used for live assignment.

| Grade | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| 0 | 9.6 / 14.9 | 72.7 / 0.4 | 6.3 / 12.3 |
| 1 | 23.3 / 8.3 | 3.3 / 43.3 | 23.8 / 13.6 |
| 2 | 24.6 / 14.3 | 2.8 / 45.1 | 23.1 / 12.2 |
| 3 | 4.1 / 32.4 | 6.7 / 16.7 | 15.3 / 18.5 |
| 4 | 6.6 / 19.7 | 0.0 / 0.0 | 12.9 / 31.4 |

On EyePACS and ODIR the clearest net benefit was in grades 1–2. On Tianjin, grade zero supplied 264.8 of the 269 DINOv3-only correct grades. Neither model recovered the four shared severe misses. Tianjin contains only six grade-3 and one grade-4 patients.

## What happened inside the reference queue?

| At 20% referral | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Lower / equal / higher cost | 59.0 / 352.4 / 46.6 | 54.0 / 33.0 / 13.0 | 41.2 / 218.6 / 37.2 |
| Cost units saved / added | 72.8 / 47.4 | 54.0 / 13.0 | 54.0 / 40.6 |
| Atto severe misses DINOv3 could rescue | 4.4 | 0.0 | 5.0 |
| Rescued / newly missed | 3.8 / 0.2 | 0.0 / 0.0 | 3.4 / 1.0 |
| Final severe misses / oracle misses | 22.4 / 21.6 | 4.0 / 4.0 | 21.8 / 19.2 |
| Final overcalls | 470.8 | 36.0 | 189.8 |
| Overcall range at optimal cost | 239.8–418.4 | 26.6–42.0 | 60.2–173.6 |

The oracle sorts by realized Atto loss minus DINOv3 loss and takes the top slots. Exchanging a lower gain for a higher one reduces cost, proving optimality. The exact-error oracle uses a separate ranking by change in correctness. A severe rescue can reduce cost even when the predicted grade remains wrong. Several equal-cost queues can have different overcall counts. The ranges average the per-seed extremes attainable by changing only ties at the cutoff. The CSV also reports the stable-order choice.

## Equal workload across earlier methods

Each oracle uses the same pair as its preceding rows at exactly 20%. Replaying the [prior experiment](dro-defer.md) reproduced all 2,400 rows. The 2,100 actual or expected referral queues exclude the 300 standalone rows.

| Student / policy | EyePACS cost | Tianjin cost | ODIR cost |
|---|---:|---:|---:|
| Original / patient-only | 0.8845 | 0.8044 | 0.8117 |
| Original / **cost oracle** | 0.7316 | 0.6672 | 0.6703 |
| Encoder-specific / patient-only | 0.8330 | 0.8176 | 0.8110 |
| Encoder-specific / **cost oracle** | 0.6712 | 0.6728 | 0.6659 |
| Consensus KD / patient-only | 0.7868 | 0.7844 | 0.7947 |
| Consensus KD / **cost oracle** | 0.6540 | 0.6424 | 0.6625 |
| Combined KD / patient-only | 0.7891 | 0.7760 | 0.7881 |
| Combined KD / direct severity | 0.7927 | 0.7672 | 0.7908 |
| Combined KD / low confidence | 0.7931 | 0.7644 | 0.7989 |
| Combined KD / cost regression | 0.7811 | 0.7548 | 0.7869 |
| Combined KD / risk-constrained | 0.7811 | 0.7504 | 0.7871 |
| Combined KD / expanded mean | 0.7811 | 0.7504 | 0.7871 |
| Combined KD / group DRO | 0.7830 | 0.7584 | 0.7896 |
| Combined KD / uniform expectation | 0.7995 | 0.7610 | 0.8006 |
| Combined KD / **cost oracle** | 0.6524 | 0.6440 | 0.6558 |
| Joint risk KD / patient-only | 0.7878 | 0.7776 | 0.7918 |
| Joint risk KD / direct severity | 0.7913 | 0.7696 | 0.7934 |
| Joint risk KD / low confidence | 0.7912 | 0.7636 | 0.7989 |
| Joint risk KD / cost regression | 0.7808 | 0.7576 | 0.7886 |
| Joint risk KD / risk-constrained | 0.7781 | 0.7624 | 0.7902 |
| Joint risk KD / expanded mean | 0.7780 | 0.7620 | 0.7899 |
| Joint risk KD / group DRO | 0.7835 | 0.7668 | 0.7910 |
| Joint risk KD / uniform expectation | 0.8011 | 0.7613 | 0.8040 |
| Joint risk KD / **cost oracle** | 0.6532 | 0.6444 | 0.6587 |

## Capacity and sensitivity

| Joint KD oracle cost | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| 10% | 0.6821 | 0.7444 | 0.6861 |
| 20% | 0.6532 | 0.6444 | 0.6587 |
| 30% | 0.6532 | 0.5444 | 0.6587 |
| 40% | 0.6532 | 0.4444 | 0.6587 |
| Mean share with strictly positive gains | 12.89% | 53.80% | 12.77% |

The final row is the mean minimum referral share needed to capture all positive gains with perfect information. It is not a recommended deployment budget. On the overlapping strict screens the 20% routing gaps were 0.1263, 0.1352 and 0.1331. The workload penalties were 0, 0.2778 and 0 respectively.

The 2,000 paired bootstrap draws per screen preserve observed grade counts, repeat the same patient indices across seeds and rerank both the reference and oracle on each draw. All three sites have informed the research. [ODIR](dro-defer.md#new-external-data) uses keyword-derived severity proxies. The results are conditional on the frozen models and samples. They do not establish clinical safety or performance with a human reviewer. No patient data were published or used for fitting. Reserved APTOS outcomes remain untouched.

## Reproduce

Complete the [group DRO evaluation](dro-defer.md#reproduce) to create the local caches and historical comparison. The plot and report tests require only aggregate files.

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_oracle_defer
python -m modules.diabetic_retinopathy.evaluation.plot_oracle_defer
python -m pytest -q
```
