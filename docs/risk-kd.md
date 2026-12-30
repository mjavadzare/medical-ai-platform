# Risk-constrained knowledge distillation

**The joint constraint reduced severe overcalls on both sites but failed the prespecified two-site test.** On EyePACS it prevented 32 net overcalls at the cost of 2.2 more severe misses per run. The increase in miss rate averaged 1.82 percentage points. Its upper 95% interval endpoint was 3.14 points, above the experimental limit of 2. Keep [combined KD](domain-kd.md) as the research reference.

## Primary result

We compared standalone Atto under joint constraints with combined KD. A severe decision means that the most likely patient grade is 3 or 4. An overcall is a severe prediction among patients with reference grade 0–2. A miss is a prediction below grade 3 among patients with grade 3–4. We required the upper paired 95% endpoint for overcalls to fall below zero and the upper endpoint for misses to stay at or below +2 percentage points on both main sites. This is a [research criterion fixed before fitting](https://github.com/mjavadzare/medical-ai-platform/commit/87b4ec5).

| Site | Overcall rate change in points (95% interval) | Miss rate change in points (95% interval) | Both criteria met |
|---|---:|---:|---|
| EyePACS | −1.48 (−1.74 to −1.23) | +1.82 (+0.83 to +3.14) | No |
| Tianjin | −0.77 (−1.14 to −0.45) | 0.00 (0.00 to 0.00) | Yes, only seven severe patients |

The zero-width Tianjin interval reflects identical decisions about severity for those seven cases within every seed. Resampling those cases cannot capture the behavior on unseen severe cases. It gives no population safety guarantee.

![Changes in severe overcalls and misses relative to combined KD across five variants, with a two-point reference line for misses](../reports/risk_kd/comparison.png)

## EyePACS

There were 2,288 patients, including 121 severe cases and 2,167 nonsevere cases. Counts are means of five matched seeds. The tables describe standalone Atto except for referral cost, which uses the frozen patient-only rule. Lower cost and Brier score are better. Cost counts one unit per wrong grade and four extra per severe miss, divided by the patient count.

| Training | Overcalls | Misses | Grade-zero recall | Atto cost | Referral cost | Severe Brier |
|---|---:|---:|---:|---:|---:|---:|
| Original | 250.2 | 47.2 | 11.02% | 0.8935 | 0.8845 | 0.1010 |
| Encoder-specific | 325.2 | 45.6 | 16.46% | 0.8470 | 0.8330 | 0.1238 |
| Four-input consensus | 528.0 | 24.8 | 21.85% | 0.7900 | 0.7868 | 0.1745 |
| Combined KD | 534.6 | 23.8 | 21.91% | 0.7872 | 0.7891 | 0.1746 |
| Fixed penalty | 452.8 | 28.4 | 21.80% | 0.7909 | 0.7868 | 0.1505 |
| Overcall only | 500.0 | 25.6 | 21.88% | 0.7883 | 0.7877 | 0.1637 |
| **Joint** | 502.6 | 26.0 | 21.88% | 0.7892 | 0.7878 | 0.1644 |
| Tighter limit | 471.4 | 27.8 | 21.67% | 0.7917 | 0.7873 | 0.1552 |
| Joint + Brier | 516.6 | 25.4 | 21.83% | 0.7887 | 0.7864 | 0.1681 |

The joint method reduced overcalls and increased misses in every seed. A [post hoc patient comparison](../reports/risk_kd/transitions.json) found 32.2 corrected and 0.2 new overcalls on average. It fixed none of the existing misses and introduced 2.2 new ones. Exact grade error dropped by 0.18 percentage points, while weighted cost rose by 0.0020 (−0.0010 to +0.0055). The fixed penalty reduced overcalls the most of the five new arms, with 4.6 more misses than combined KD. In the exploratory comparisons the upper miss-rate endpoint exceeded +2 points in all five arms.

## Tianjin

There were 500 patients, including 493 nonsevere patients. In all five variants, each of the seven severe patients kept the same severe or nonsevere decision as combined KD within each matched seed. Four were missed on average.

| Training | Overcalls | Misses | Grade-zero recall | Atto cost | Referral cost | Severe Brier |
|---|---:|---:|---:|---:|---:|---:|
| Original | 28.2 | 5.2 | 3.24% | 0.8736 | 0.8044 | 0.0554 |
| Encoder-specific | 33.4 | 4.6 | 2.58% | 0.8768 | 0.8176 | 0.0612 |
| Four-input consensus | 39.8 | 4.0 | 7.14% | 0.8424 | 0.7844 | 0.0695 |
| Combined KD | 45.8 | 4.0 | 7.58% | 0.8440 | 0.7760 | 0.0764 |
| Fixed penalty | 39.4 | 4.0 | 7.58% | 0.8428 | 0.7760 | 0.0659 |
| Overcall only | 42.4 | 4.0 | 7.58% | 0.8440 | 0.7756 | 0.0713 |
| **Joint** | 42.0 | 4.0 | 7.53% | 0.8444 | 0.7776 | 0.0709 |
| Tighter limit | 39.2 | 4.0 | 7.47% | 0.8440 | 0.7812 | 0.0662 |
| Joint + Brier | 44.2 | 4.0 | 7.80% | 0.8424 | 0.7788 | 0.0738 |

Joint training corrected 3.8 overcalls on average and introduced none. Its cost difference was +0.0004 (−0.0020 to +0.0028). Grade-zero recall remained low at 7.53%. The bias toward higher grades persisted despite fewer severe overcalls.

## Probability estimates and referral

The binary severe Brier score uses the squared error of the **sum** of probabilities for grades 3–4 against a binary severe label. The grade decision still uses the five-way argmax. As a secondary diagnostic, we computed expected calibration error (ECE) for this same probability using ten equal-width bins and weighting the absolute gaps by bin frequency. The uncertainty gap is the mean absolute difference between student and teacher maximum probabilities.

| Standalone metric | EyePACS combined → joint | Tianjin combined → joint |
|---|---:|---:|
| Severe Brier | 0.1746 → 0.1644 | 0.0764 → 0.0709 |
| Severe ECE | 0.2169 → 0.2037 | 0.1046 → 0.0962 |
| Five-grade Brier | 1.1373 → 1.1329 | 1.2138 → 1.2158 |
| Uncertainty gap | 0.2095 → 0.2095 | 0.2293 → 0.2283 |

With 458 EyePACS referrals, patient-only overcalls went from 547.4 to 516.4 and misses from 21.8 to 23.0. The secondary miss-rate difference was +0.99 points (+0.17 to +1.65). With 100 Tianjin referrals, overcalls fell from 43.2 to 39.2 and misses stayed at 4.0. The referral analysis was secondary and does not change the standalone outcome.

| Joint training | Atto alone | Patient-only | Direct severity | Expected uniform referral | DINOv3 on everyone |
|---|---:|---:|---:|---:|---:|
| EyePACS | 0.7892 | 0.7878 | 0.7913 | 0.8011 | 0.8490 |
| Tianjin | 0.8444 | 0.7776 | 0.7696 | 0.7613 | 0.4288 |

Uniform referral is the expectation for a random subset of the same size, weighting the two standalone costs by the fractions retained and referred. The full teacher processes about five times as many patients as either referral rule. The same DINOv3 head and frozen routers served all new variants and combined KD.

## Source constraints and training

We replayed the previous five combined students exactly. Each of 25 additional heads used the same frozen encoders, out-of-fold teacher, 200 DeepDRiD training patients, normalization, paired inputs, ordering and optimizer. The first ten epochs reproduced the supervised and distillation objective. For epochs 11–30, we added patient-level risk penalties from the [protocol](risk-kd-protocol.md).

We approximated a severe decision with the sigmoid of the highest severe logit minus the highest nonsevere logit. The two risks average this score on nonsevere patients and its complement on severe patients. At each epoch end we measured training risks on clean, geometry and resolution versions with weights 1/2, 1/3 and 1/6. Each limit is relative to the same seed's final combined head. For each active risk we adjusted the penalty multiplier by five times its signed excess over the limit and clipped the result to [0, 10]. During optimization, inverse source group frequencies normalize minibatch contributions. The final checkpoint was used regardless of feasibility.

| Training | Mean soft overcall risk | Mean soft miss risk | Runs meeting all active limits |
|---|---:|---:|---:|
| Combined KD | 0.04692 | 0.11996 | Reference |
| Fixed overcall penalty of one | 0.02740 | 0.12344 | No limit |
| Overcall only, 80% of reference | 0.03823 | 0.12279 | 0/5 |
| Joint, 80% overcall and 100% miss | 0.03726 | 0.11761 | 4/5 |
| Tighter, 60% overcall and 100% miss | 0.03016 | 0.11913 | 0/5 |
| Joint + binary Brier loss | 0.03535 | 0.09177 | 5/5 |

Meeting the training limits did not ensure transfer. For example, the Brier variant met both training limits in five runs but its EyePACS miss-rate interval extended to +2.81 points.

## Scope and reproducibility

All 960 previous rows were reproduced exactly. The [complete CSV](../reports/risk_kd/runs.csv) contains 1,360 rows for 17 methods, four inference policies, four samples and five seeds. Each of 2,000 paired bootstrap draws resampled patients within observed grades and shared the indices across seeds and methods. Referral queues were reranked for each draw. The intervals condition on fitted models and grade counts. The [transition analysis](../reports/risk_kd/transitions.json) additionally checks all five variants against combined KD. These secondary comparisons have no multiplicity adjustment.

The overlapping strict EyePACS sample (1,216 patients) showed the same limitation, with a +1.90 point miss-rate difference (+0.32 to +3.81). Only one severe patient remained in the strict Tianjin sample (108 patients). Both cohorts informed the design. Neither contributed to training, calibration or threshold tuning. The 697 reserved APTOS outcomes and serving model remain untouched.

A useful next test is to constrain the actual patient decisions on held-out source predictions and compare with the training surrogates at fixed referral capacity. Reserve a new cohort with more severe cases for confirmation.

### Reproduce

Start with the [domain KD setup](domain-kd.md#reproduce). Local caches and checkpoints are required for fitting and scoring. The plot and aggregate report tests read only tracked files.

```bash
python -m modules.diabetic_retinopathy.training.risk_kd
python -m modules.diabetic_retinopathy.evaluation.compare_risk_kd
python -m modules.diabetic_retinopathy.evaluation.risk_transitions
python -m modules.diabetic_retinopathy.evaluation.plot_risk_kd
python -m pytest -q
```

[Training traces](../reports/risk_kd/training.json) · [All scores and intervals](../reports/risk_kd/comparison.json) · [Per-seed results](../reports/risk_kd/runs.csv)
