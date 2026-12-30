# A complete grade-zero cascade at 20% referral

**Keep joint risk KD with constrained referral as the reference.** Protected Atto agreement improved grade-zero recall and reduced weighted error cost on all three main samples. It increased the fraction of severe patients graded zero on EyePACS and Tianjin. Only ODIR passed all prespecified criteria, and its grades are keyword-derived proxies.

[Protocol](risk-cascade-protocol.md) · [Aggregate results](../reports/risk_cascade/comparison.json) · [Seed and repeat counts](../reports/risk_cascade/runs.csv) · [Prior selective experiment](risk-adaptation.md)

![Paired differences for the three main sites](../reports/risk_cascade/paired.png)

## How every patient receives a grade

1. Two Atto-based heads score grade zero. The source head and a locally adapted head with a severe margin must both exceed their separately calibrated cutoffs. The primary experiment uses 100 fitting patients and 100 separate calibration patients. Each rank cutoff uses the previous 10% nonzero-group target.
2. The joint risk KD Atto model produces a five-grade prediction and a frozen referral priority. Protect everyone in the top 20% rounded up and every Atto prediction of grade 3–4. Among the rest, accept agreeing candidates as grade zero and keep Atto's result for everyone else.
3. Use the frozen DINOv3 model for the final grade of each referred patient. This is a model specialist. No human decisions are observed.

In the protected policy, Atto runs on everyone and the referral queue is identical to the reference. The gate can change grades 1–2 to 0. It cannot create or remove a severe miss, defined as a true grade 3–4 graded below 3. It **can** change an existing miss from grade 1 or 2 to grade 0. The historical cost assigns each of these errors five units, so the worsening is invisible to that metric. The gate target applies to its own calls. Downstream Atto and DINOv3 also issue zero grades, so the final false-zero rate can exceed 10%.

## Primary result

Differences are protected agreement minus the constrained reference with conditional 95% paired percentile intervals. Cost is per patient. All rate differences are percentage points. Differences use unrounded estimates.

| Site | Patients / referred | Cost | Zero recall | False zero, grades 1–4 | False zero, grades 3–4 |
|---|---:|---:|---:|---:|---:|
| EyePACS | 2,288 / 458 | −0.0050 (−0.0065 to −0.0037) | +0.80 (+0.61 to +0.98) | +0.42 (+0.24 to +0.59) | +0.13 (0 to +0.35) |
| Tianjin | 500 / 100 | −0.0196 (−0.0268 to −0.0128) | +2.87 (+1.96 to +3.90) | +0.87 (+0.28 to +1.63) | +1.43 (+0.86 to +1.43) |
| ODIR | 1,485 / 297 | −0.0072 (−0.0103 to −0.0036) | +1.77 (+1.28 to +2.24) | +1.28 (+0.82 to +1.78) | 0 (0 to 0) |

The severe miss difference was exactly zero by construction. The decision rule required evidence for lower cost and higher recall, upper endpoints of at most +2 points for false zeros and at most zero for both severe errors. All main sites had to pass. The zero-width ODIR interval reflects the observed decisions. It offers no protection against unseen failures.

| Mean count per run | Zero exits | Corrected zeros | New exact errors | Patients with grades 3–4 |
|---|---:|---:|---:|---:|
| EyePACS | 120.02 | 12.84 | 1.34 | 121 |
| Tianjin | 20.98 | 10.46 | 0.68 | 7 |
| ODIR | 93.64 | 15.56 | 4.92 | 82 |

Exits include patients the reference already classified as zero. New exact errors count previously correct predictions that became incorrect. Changes between two incorrect grades are visible in the confusion matrices. Exact error remains above 70% in all primary runs on average.

## Comparisons at identical referral counts

Cost equals the exact error rate plus four times the number of severe misses divided by all patients. Other values are percentages. Zero recall uses true zeros, false zero uses grades 1–4, and the two severe outcomes use grades 3–4. The four historical controls use no local labels. Cascades use 200 local labels per fit unless marked otherwise.

### EyePACS

| System | Cost | Zero recall | False zero | Severe to zero | Severe miss | Exact error |
|---|---:|---:|---:|---:|---:|---:|
| Original patient queue | 0.8845 | 10.86 | 7.22 | 2.98 | 34.71 | 81.11 |
| Group DRO | 0.7835 | 22.33 | 11.80 | 2.98 | 18.18 | 74.50 |
| Constrained reference | 0.7781 | 22.82 | 11.89 | 3.14 | 18.51 | 73.89 |
| Guarded multiplier | 0.7113 | 33.51 | 17.86 | 3.97 | 18.51 | 67.21 |
| Agreement, 50 labels | 0.7739 | 23.50 | 12.38 | 3.24 | 18.51 | 73.48 |
| **Protected agreement** | 0.7730 | 23.62 | 12.30 | 3.27 | 18.51 | 73.39 |
| Early exit and refill | 0.7688 | 24.36 | 12.70 | 3.93 | 18.79 | 72.90 |
| Refill with veto | 0.7702 | 24.12 | 12.54 | 3.82 | 18.69 | 73.07 |
| Projected | 0.7471 | 27.76 | 14.70 | 3.50 | 18.51 | 70.79 |
| 95% confidence | 0.7740 | 23.43 | 12.10 | 3.19 | 18.51 | 73.48 |
| Source calibration | 0.7613 | 25.44 | 13.05 | 3.45 | 18.51 | 72.21 |
| DINOv3 agreement* | 0.7592 | 25.74 | 13.09 | 3.14 | 18.51 | 72.00 |

### Tianjin

| System | Cost | Zero recall | False zero | Severe to zero | Severe miss | Exact error |
|---|---:|---:|---:|---:|---:|---:|
| Original patient queue | 0.8044 | 14.01 | 14.12 | 14.29 | 62.86 | 76.92 |
| Group DRO | 0.7668 | 21.81 | 18.38 | 2.86 | 57.14 | 73.48 |
| Constrained reference | 0.7624 | 22.09 | 19.12 | 0.00 | 57.14 | 73.04 |
| Guarded multiplier | 0.6960 | 32.09 | 23.09 | 0.00 | 57.14 | 66.40 |
| Agreement, 50 labels | 0.7584 | 22.81 | 19.84 | 0.00 | 57.14 | 72.64 |
| **Protected agreement** | 0.7428 | 24.96 | 19.99 | 1.43 | 57.14 | 71.08 |
| Early exit and refill | 0.7342 | 26.40 | 20.82 | 4.86 | 57.14 | 70.22 |
| Refill with veto | 0.7350 | 26.29 | 20.79 | 4.86 | 57.14 | 70.30 |
| Projected | 0.7068 | 30.49 | 23.21 | 2.86 | 57.14 | 67.48 |
| 95% confidence | 0.7522 | 23.57 | 19.50 | 0.00 | 57.14 | 72.02 |
| Source calibration | 0.7156 | 29.40 | 22.47 | 0.00 | 57.14 | 68.36 |
| DINOv3 agreement* | 0.7356 | 26.02 | 20.04 | 0.00 | 57.14 | 70.36 |

### ODIR

| System | Cost | Zero recall | False zero | Severe to zero | Severe miss | Exact error |
|---|---:|---:|---:|---:|---:|---:|
| Original patient queue | 0.8117 | 11.56 | 4.93 | 0.24 | 25.85 | 75.46 |
| Group DRO | 0.7910 | 15.78 | 6.95 | 0.98 | 25.37 | 73.49 |
| Constrained reference | 0.7902 | 16.28 | 7.19 | 1.22 | 26.59 | 73.14 |
| Guarded multiplier | 0.7550 | 23.79 | 11.59 | 1.22 | 26.59 | 69.63 |
| Agreement, 50 labels | 0.7850 | 17.55 | 8.19 | 1.24 | 26.59 | 72.62 |
| **Protected agreement** | 0.7830 | 18.04 | 8.47 | 1.22 | 26.59 | 72.43 |
| Early exit and refill | 0.7738 | 19.87 | 9.21 | 1.63 | 26.90 | 71.44 |
| Refill with veto | 0.7761 | 19.40 | 9.06 | 1.32 | 26.66 | 71.72 |
| Projected | 0.7547 | 23.82 | 11.13 | 1.63 | 26.59 | 69.60 |
| 95% confidence | 0.7814 | 18.13 | 8.00 | 1.32 | 26.59 | 72.27 |
| Source calibration | 0.7732 | 20.39 | 10.75 | 1.22 | 26.59 | 71.45 |
| DINOv3 agreement* | 0.7713 | 20.28 | 9.06 | 1.22 | 26.59 | 71.26 |


\* DINOv3 agreement requires large-encoder features for every patient despite the same number of final DINOv3 grades. Other cascades use Atto features for the gate. This is a frozen-output simulation with no timing or energy claims.

- **Queue replacement** lets the agreement gate exit before grading and refills freed slots in the same held-out fold. The unguarded version replaced 11.40, 5.68 and 17.88 referrals per run on average. On Tianjin, severe-to-zero rose from 0% to 4.86%. Vetoing severe Atto decisions still permitted queue changes and did not remove this increase.
- **More permissive decisions** improved recall further. The previous guarded fourfold multiplier and the projected head alone both exceeded the two-point allowance for additional false zeros on all three main cohorts. The source-calibrated comparator spends all 200 labels on the threshold.
- **Stricter gates** include the earlier high-confidence binomial rule and the severe conformal rule. The latter never had 19 severe calibration patients, so it always returned the complete constrained reference. Its duplicate rows remain in the raw results.
- **Smaller budget** uses 25 fitting and 25 calibration patients. It produced less recall improvement than 100/100 on each main site. These exploratory alternatives were not selected as replacements after inspecting target outcomes.

## Strict screens and limitations

| Site | Labels | Reference → agreement cost | Zero recall (%) | Severe to zero (%) |
|---|---:|---:|---:|---:|
| EyePACS | 200 | 0.7908 → 0.7868 | 21.56 → 22.19 | 3.17 → 3.37 |
| Tianjin | 50 | 0.7611 → 0.7611 | 19.77 → 19.77 | 0 → 0 |
| ODIR | 200 | 0.7867 → 0.7810 | 18.01 → 19.56 | 0.98 → 0.98 |

Strict Tianjin has 108 patients, including one severe case, and cannot support a 200-label fit. No agreement exit was enabled at 50. The other strict screens overlap their main cohorts. Tianjin's seven severe patients make its rates highly sensitive to individual decisions. [ODIR grades](dro-defer.md#new-external-data) are proxies. All sites informed research. No independent confirmation, clinical safety or deployment readiness follows.

Ten target-label permutations per fold are crossed with five matched grader seeds. Held-out patients are never used to fit or calibrate their own gate. The 2,000 paired patient bootstrap draws preserve grade counts, keep repeats together and rerank referrals on each draw. Intervals condition on the observed fits, partitions and grade mix without multiplicity correction. The next experiment should price severe-to-zero separately and evaluate vetoes on independently adjudicated severe cases.

## Reproduce

Complete the [risk adaptation setup](risk-adaptation.md#scope-and-reproduction) and retain the original [grade-zero controls](grade-zero.md#scope-and-reproduction). The evaluation verifies 90 historical seed-level confusion matrices, six guarded mean matrices and 660 gate count records. The chart and report test require only committed aggregates.

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_risk_cascade
python -m modules.diabetic_retinopathy.evaluation.plot_risk_cascade
python -m pytest -q tests/test_risk_cascade.py tests/test_compare_risk_cascade.py tests/test_risk_cascade_reports.py
```

The CSV contains 120 historical and 4,400 cascade rows. Each stores counts for all 25 confusion cells, covering every patient exactly once per run. No patient features or individual predictions are published. The reserved APTOS test outcomes and inference service were untouched.
