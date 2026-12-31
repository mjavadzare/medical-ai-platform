# Independent severe-case validation and risk bounds

[Locked protocol and development amendment](severe-validation-protocol.md) · [Screening audit](../reports/severe_validation/audit.json) · [Patient counts and bounds](../reports/severe_validation/comparison.json) · [Prior asymmetric cascade](asymmetric-cascade.md)

**The prespecified risk criteria failed.** In 385 new severe patients the primary system gave 7 a grade of zero and 82 a grade below three. Its development selector retained the constrained reference. Both separately evaluated active gates made zero additional severe-to-zero errors, but neither met all statistical limits. Keep the research reference unchanged.

![Point estimates, simultaneous upper limits and locked targets](../reports/severe_validation/risk.png)

## Scope

The new patients come from the previously unused suffix of [EyePACS resized version 7](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized/versions/7). Patient IDs are disjoint from development. The acquisition source was already familiar. The [published description of Kaggle EyePACS grading](https://pmc.ncbi.nlm.nih.gov/articles/PMC8275626/) describes a single grader. No new expert adjudication was performed. The statistical checks concern errors against those labels under a specified sampling model. They establish neither independent-site performance nor clinical safety.

Both eyes stay together and the higher eye grade is the patient target. We excluded the entire original draw of 2,500 before selecting either group, including patients screened out previously. One group contains the next 1,500 patients in fixed hash order regardless of grade. The other uses every grade 3–4 patient among the remaining 13,563. Estimates from these groups are kept separate. The severe-enriched group cannot estimate population prevalence, overall referral workload or grade-zero recall.

| Sample | Before screening | Main | Strict | Main grades 0 / 1 / 2 / 3 / 4 |
|---|---:|---:|---:|---|
| All grades | 1,500 | 692 | 586 | 471 / 62 / 112 / 19 / 28 |
| Severe only | 727 | 385 | 326 | 0 / 0 / 0 / 181 / 204 |

We found zero exact RGB matches in 4,454 new images, internally or against previous banks. The main screen excluded either-eye perceptual matches to previous banks at Hamming distance at most four. There were 8,533 candidate image pairs against the original 5,000 EyePACS photographs alone. These are similarity flags, not proof of identity. The filter removed 342 of 727 severe patients and 808 of 1,500 all-grade patients. This large selection effect limits generalization. Strict screening also removes internal perceptual candidates. The screens overlap. Pretraining overlap and duplicate identities under other IDs cannot be ruled out.

## Severe-case results

For each endpoint, the first number is the observed count out of 385. The two percentages give the observed rate and its simultaneous upper confidence bound. Additional zeros are new zero calls when constrained referral had assigned a nonzero grade. Any severe miss includes a prediction of zero, one or two.

| Policy | Severe to zero, limit 5% | Any miss, limit 20% | Additional zeros, limit 1% |
|---|---:|---:|---:|
| Primary 10, reference fallback | 7 · 1.82% / **3.89%** | 82 · 21.30% / 26.11% | 0 · 0% / 1.06% |
| Active 40, projected grade 1 | 16 · 4.16% / 7.26% | 64 · 16.62% / 21.65% | 0 · 0% / 1.24% |
| Active 50, agreement grade 1 | 18 · 4.68% / 7.91% | 72 · 18.70% / 23.92% | 0 · 0% / 1.24% |

Only the primary severe-to-zero endpoint met its limit. With 385 patients the primary maximum passing counts were 10 zeros and 60 misses. Active policies needed at most 9 zeros and 58 misses each. Even zero additions could not meet the 1% precision requirement. All three passed the separate descriptive zero-addition check. The primary fallback cannot add errors by construction.

### Comparison with previous methods

Cells give final grade-zero count / total severe misses on the same patients. Both single graders use all 385 patients as standalone benchmarks. The other rows share the fixed-threshold referral mask within a seed. Results from different seeds also reflect different frozen graders. Never treat the five runs as five cohorts.

| Policy | Seed 10 | Seed 40 | Seed 50 |
|---|---:|---:|---:|
| Atto only | 12 / 94 | 20 / 72 | 20 / 78 |
| DINOv3 only | 6 / 142 | 12 / 143 | 8 / 132 |
| Constrained referral | 7 / 82 | 16 / 64 | 18 / 72 |
| Projected only | 9 / 82 | 17 / 64 | 18 / 72 |
| Agreement | 7 / 82 | 16 / 64 | 18 / 72 |
| Confidence gate | 7 / 82 | 16 / 64 | 18 / 72 |
| Selected asymmetric | 7 / 82 | 16 / 64 | 18 / 72 |

The selected policies changed no final grade in the severe sample. DINOv3 alone assigned fewer zeros than the constrained system but missed more severe cases. This is why both endpoints matter. The protected gate can only convert an existing grade 1 or 2 to zero. It cannot correct the overall severe miss rate. The remaining seeds 20 and 30 had 24 / 103 and 13 / 75 with the unchanged reference. On the stricter 326-patient sample the selected results were 6 / 72, 12 / 55 and 16 / 61 for seeds 10, 40 and 50.

| Seed | Grade 3 zero / missed out of 181 | Grade 4 zero / missed out of 204 | Referred among 385 |
|---|---:|---:|---:|
| 10 | 3 / 48 | 4 / 34 | 44 |
| 40 | 8 / 37 | 8 / 27 | 40 |
| 50 | 6 / 40 | 12 / 32 | 40 |

## Separate all-grade workload check

With the fixed threshold, 154, 149 and 150 of 692 patients were referred for seeds 10, 40 and 50. With batch reranking, all three sent 139 patients. Below, each cell gives grade-zero recall (%) / false zeros among grades 1–4 (%) / mean asymmetric cost in the matched-capacity batch. Scores are descriptive. No risk bounds from the severe sample transfer to this queue.

| Method | Seed 10 | Seed 40 | Seed 50 |
|---|---:|---:|---:|
| Constrained | 16.56 / 8.60 / 1.4725 | 21.66 / 11.76 / 1.3974 | 25.69 / 9.05 / 1.4147 |
| Projected | 18.68 / 9.95 / 1.4624 | 24.63 / 13.12 / 1.3829 | 28.03 / 9.95 / 1.3988 |
| Agreement | 17.20 / 9.50 / 1.4711 | 22.93 / 12.22 / 1.3902 | 26.54 / 9.50 / 1.4104 |
| Selected asymmetric | 16.56 / 8.60 / 1.4725 | 24.20 / 12.22 / 1.3815 | 25.90 / 9.50 / 1.4147 |

The active policies changed 13 and 2 grades respectively with matching referral capacity. Seed 40 increased recall and lowered mean cost at the expense of more false zeros. Seed 50 barely changed recall or cost. No policy was chosen using these observations. The [previous study](asymmetric-cascade.md) averaged multiple development fits and grader seeds. Direct comparisons here reuse the new patients and matched models instead of comparing across incompatible cohorts.

## Why there are two referral rules

The original queue sends exactly the top 20% of the batch, rounded up. The resulting outcomes are dependent because a change in one patient's priority can displace someone else. Ranking only severe patients also changes the case mix. For risk inference we therefore fixed a patient-wise cutoff at the lowest priority sent in the original screened EyePACS development cohort. It can send more or fewer than 20% of new patients. Only the all-grade group also receives the historical matched-capacity analysis.

The joint risk KD Atto grader, DINOv3 specialist and router came from the earlier study. We reproduced the five development referral confusion matrices. All fitting and calibration use the same prior 100 + 100 development patients across seeds. The first seed was locked as primary. Development replay selected the unchanged reference for seeds 10, 20 and 30. We added a separate supplemental family for active seeds 40 and 50 before scoring new patients. No evaluation patient was used for selection or training. The protected gates can change grades 1–2 to zero, preserving referral decisions and the severe miss rate.

For each prespecified endpoint the upper bound is the [one-sided exact binomial limit](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm). The primary family spends 0.05/3 per bound. The secondary family spends 0.05/6 across two policies and three endpoints. Bonferroni controls each family separately even though seeds use the same patients. No claim of joint 95% coverage across both families follows. The model assumes independent, identically distributed patient outcomes conditional on the fixed policies and screen. A patient contributes once per policy. Unrecognized duplicates, dependence across clinics and label error can weaken that interpretation. The limits are research preferences.

## Reading a failed limit

With zero events the upper bound is one minus alpha raised to the power 1/n. A 1% added-error limit requires at least 408 severe patients at alpha 0.05/3 or 477 at alpha 0.05/6 **even with no added errors**. The 385-patient cohort yields respective zero-event bounds of 1.058% and 1.236%. This sample cannot establish that endpoint under either family. A failing upper limit can reflect insufficient precision even when the point estimate lies below the target. The risk test evaluates the chosen procedure against its prespecified requirements.

A future confirmatory study should prospectively fix the sample size with allowance for observed errors and exclusions. Use a new acquisition site with adjudicated bilateral labels, keep its representative workload sample separate from the severe stratum and lock the policy before evaluation. The retrospective results do not justify changing the serving model.

## Reproduce

Complete the [previous cascade setup](asymmetric-cascade.md#reproduce) including the [pinned bilateral archive](patient-external.md#reproduce), prior image banks and frozen weights. Preparation rebuilds all reference fingerprints and encodes only retained eyes. Model features and patient-level records remain local. The chart and report tests read the committed aggregates.

```bash
python -m modules.diabetic_retinopathy.evaluation.severe_data
python -m modules.diabetic_retinopathy.evaluation.compare_severe
python -m modules.diabetic_retinopathy.evaluation.plot_severe_validation
python -m pytest -q tests/test_severe_data.py tests/test_severe_risk.py tests/test_compare_severe.py tests/test_severe_validation_reports.py
```

The archive contains no individual patient IDs, images or scores. Only image fingerprints from the historical APTOS manifest participate in duplicate screening. No reserved APTOS test outcomes entered the analysis.
