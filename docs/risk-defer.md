# Risk-constrained learning to defer

**The new router lowered cost on EyePACS and Tianjin, but the primary test failed on Tianjin.** With 20% referral, the combined KD system averaged 22.4 fewer severe overcalls on EyePACS. On Tianjin it made 0.2 more. A secondary analysis using the joint risk KD student met both numerical criteria on both cohorts. Keep that combination as a candidate for fresh evaluation.

## Primary comparison

The [protocol](risk-defer-protocol.md) was [committed before fitting](https://github.com/mjavadzare/medical-ai-platform/commit/378053c). We compared two policies with exactly the same combined KD Atto student, filter-heavy DINOv3 fallback and referral capacity. Each referral replaces the student's decision for the entire patient. The target is the higher reference eye grade. Cost per patient counts one unit per wrong grade and four extra per severe miss.

| Constrained minus patient-only | EyePACS, 2,288 patients | Tianjin, 500 patients |
|---|---:|---:|
| Referrals per policy | 458 | 100 |
| Cost difference | −0.0080 (−0.0132 to −0.0026) | −0.0256 (−0.0440 to −0.0100) |
| Overcall rate change, percentage points | −1.03 (−1.27 to −0.79) | +0.04 (−0.37 to +0.37) |
| Miss rate change, percentage points | −0.33 (−1.49 to +0.66) | 0.00 (0.00 to 0.00) |
| Grade-zero recall | 22.13% → 22.65% | 20.49% → 23.57% |
| Both criteria met | Yes | No |

We required the upper 95% endpoint for the overcall rate difference to be below zero and the upper endpoint for the miss rate difference to be at most +2 percentage points on each main site. An overcall is a prediction of grade 3–4 among patients with grades 0–2 (2,167 on EyePACS and 493 on Tianjin). A miss is a prediction below 3 among patients with grades 3–4 (121 and seven respectively). The zero-width Tianjin miss interval reflects the observed paired sample and cannot establish safety on new severe cases.

## Equal workload comparisons

Each row uses 20% referral rounded up. Counts are averages across five matched seeds. Uniform referral is the exact expected outcome of sending a random subset of the same size. Direct severity prioritizes uncertain predictions with high severe probability below the decision boundary. Low confidence ranks by one minus the highest patient probability. Cost regression uses the new router without the two additional risk weights.

| Student and referral rule | EyePACS cost | Overcalls | Misses | Tianjin cost | Overcalls | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Original · patient-only | 0.8845 | 256.6 | 42.0 | 0.8044 | 24.2 | 4.4 |
| Encoder-specific · patient-only | 0.8330 | 355.8 | 33.4 | 0.8176 | 30.4 | 4.2 |
| Consensus · patient-only | 0.7868 | 540.4 | 22.4 | 0.7844 | 37.2 | 4.0 |
| Combined · patient-only | 0.7891 | 547.4 | 21.8 | 0.7760 | 43.2 | 4.0 |
| Combined · direct severity | 0.7927 | 535.6 | 21.2 | 0.7672 | 41.8 | 4.0 |
| Combined · low confidence | 0.7931 | 460.4 | 26.0 | 0.7644 | 30.2 | 4.4 |
| Combined · uniform expectation | 0.7995 | 453.8 | 29.1 | 0.7610 | 37.2 | 4.1 |
| Combined · cost regression | 0.7811 | 543.8 | 20.8 | 0.7548 | 45.4 | 4.0 |
| **Combined · constrained** | 0.7811 | 525.0 | 21.4 | 0.7504 | 43.4 | 4.0 |
| Joint · patient-only | 0.7878 | 516.4 | 23.0 | 0.7776 | 39.2 | 4.0 |
| Joint · direct severity | 0.7913 | 507.4 | 22.2 | 0.7696 | 37.8 | 4.0 |
| Joint · low confidence | 0.7912 | 429.0 | 26.6 | 0.7636 | 27.4 | 4.2 |
| Joint · uniform expectation | 0.8011 | 428.2 | 30.8 | 0.7613 | 34.2 | 4.1 |
| Joint · cost regression | 0.7808 | 517.0 | 22.0 | 0.7576 | 41.8 | 4.0 |
| **Joint · constrained** | 0.7781 | 470.8 | 22.4 | 0.7624 | 36.0 | 4.0 |

**What did the constraints add?** Comparing against the new cost regression isolates the weighting change. On EyePACS, combined KD with constraints and cost regression tied on cost. Constraints reduced overcalls by 18.8 and increased misses by 0.6. On Tianjin, constraints reduced overcalls by 2.0 at the same observed miss count. The cost difference was −0.0044 (−0.0080 to +0.0024). The contrast with the historical patient-only policy also changes the features and training predictions.

**Secondary student.** With the joint risk KD student, constrained referral reduced overcall rates relative to its own patient-only policy by 2.10 points on EyePACS (−2.44 to −1.78) and 0.65 points on Tianjin (−1.18 to −0.08). The miss-rate changes were −0.50 points (−1.49 to +0.33) and 0.00 points. Both numerical checks also passed on its overlapping strict subsets. On Tianjin its cost of 0.7624 was slightly higher than uniform referral at 0.7613. This secondary comparison does not replace the prespecified test.

## Coverage and capacity

Coverage is the fraction of patients whose final grade comes from Atto. Retained error is the fraction graded incorrectly within that subset. Final cost includes everyone, including patients sent to DINOv3. Each capacity has its own fitted weights, so the referral sets need not be nested.

![System cost and retained Atto error versus coverage for combined distillation on both datasets](../reports/risk_defer/coverage.png)

| Referral share | EyePACS cost, combined | EyePACS cost, joint | Tianjin cost, combined | Tianjin cost, joint |
|---|---:|---:|---:|---:|
| 0%, Atto only | 0.7872 | 0.7892 | 0.8440 | 0.8444 |
| 10%, smallest source violation | 0.7865 | 0.7854 | 0.8076 | 0.8072 |
| 20%, primary capacity | 0.7811 | 0.7781 | 0.7504 | 0.7624 |
| 30% | 0.7809 | 0.7775 | 0.7056 | 0.7128 |
| 40% | 0.7900 | 0.7850 | 0.6664 | 0.6720 |
| 100%, DINOv3 only | 0.8490 | 0.8490 | 0.4288 | 0.4288 |

The intermediate rows use the constrained policy. EyePACS cost changed little from 20% to 30% and increased at 40%. Tianjin benefited much more from the larger model. At 40%, combined KD with cost regression reached 0.6584 on Tianjin versus 0.6664 with constraints, but made 42.8 overcalls versus 33.8. Capacity comparisons are descriptive.

## How we trained the router

We used only 200 screened DeepDRiD training patients. For every seed and outer fold, we held out 40 complete patients, fitted a DINOv3 head on the other 160 and reproduced the previous two-field teacher predictions exactly. Within those 160 patients we generated new five-fold teacher targets for both [combined KD](domain-kd.md) and [joint risk KD](risk-kd.md). The full procedure fitted 125 inner teacher heads, 25 outer teacher heads and 50 student heads. We used fold-specific normalization. The two single-field simulations each used one photograph per eye and kept each patient's eyes together.

For each seed and student, three ridge regressions with penalty 50 predict the reduction in weighted cost, severe overcalls and severe misses from switching to DINOv3. The regressions use the previous symmetric patient and eye features from Atto alone. At inference the score is predicted cost reduction plus the weighted predicted overcall and miss reductions. The highest scores receive the available slots, with the same stable ordering for ties as earlier evaluations. DINOv3 outputs and labels are used for fitting and retrospective evaluation only.

We searched 81 pairs of nonnegative risk weights, shared across seeds at each capacity. Among pairs with at least one percentage point lower training overcall rate and no higher miss rate than the previous patient-only policy, we minimized mean post-referral cost. These checks use actual grade decisions on the router's training examples. The graders generated those predictions out of fold. The router itself used all source examples for fitting and weight selection. Its training feasibility is not independent validation.

| Referral share | Combined weights (overcall, miss) | Feasible pairs | Joint weights (overcall, miss) | Feasible pairs |
|---|---:|---:|---:|---:|
| 10% | (8, 16) | 0 | (16, 32) | 0 |
| 20% | (1, 0) | 11 | (2, 0.25) | 11 |
| 30% | (1, 0) | 6 | (2, 0.5) | 7 |
| 40% | (4, 4) | 7 | (2, 1) | 4 |

At 10% both students fell short of the required source overcall reduction by 0.71 percentage points. We kept the smallest-violation policies as specified. A zero miss weight at 20% on combined KD still leaves the original four-unit miss penalty in the cost term.

## Inference and limitations

We replayed 400 historical rows exactly and published 1,280 rows across four samples, five seeds and the historical and new policies. The 20% comparisons use 2,000 paired bootstrap draws stratified by observed patient grade. Each draw reranks the queue at fixed capacity and averages same-seed differences. Intervals condition on fitted models and observed grade counts. We did not adjust secondary comparisons for multiplicity.

On the overlapping strict screens, the primary student's overcall rate difference was −1.02 points on EyePACS (1,216 patients, interval −1.42 to −0.73) and −0.56 on Tianjin (108 patients, interval −1.50 to 0.00). The latter again failed the strict upper-endpoint rule. Only one severe patient remains in the strict Tianjin sample.

Both target cohorts motivated the design. No target fitting or calibration was performed. These are retrospective comparisons of two models using cached features. Human review, clinical outcomes and serving latency were not evaluated. The demo and reserved APTOS test outcomes remain unchanged. The next test should freeze joint KD and its router and evaluate them on new patients with more severe cases.

## Reproduce

Complete the [risk KD setup](risk-kd.md#reproduce) first. Keep all image, feature, patient prediction and checkpoint files local. Plotting and the report checks use aggregate files.

```bash
python -m modules.diabetic_retinopathy.training.risk_defer_oof
python -m modules.diabetic_retinopathy.training.risk_defer
python -m modules.diabetic_retinopathy.evaluation.compare_risk_defer
python -m modules.diabetic_retinopathy.evaluation.plot_risk_defer
python -m pytest -q
```

[Cross-fitting audit](../reports/risk_defer/crossfit.json) · [Router weights and feasibility](../reports/risk_defer/routers.json) · [Results and intervals](../reports/risk_defer/comparison.json) · [Per-seed comparisons](../reports/risk_defer/runs.csv)
