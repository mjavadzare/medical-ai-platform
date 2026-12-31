# Asymmetric risk and uncertainty in the five-grade cascade

**Keep constrained referral as the research reference.** The selected policy reduced average asymmetric cost and improved grade-zero recall on all three main cohorts. Each site still had at least one additional severe-to-zero decision across the matched runs, violating the prespecified criterion. The entropy veto contributed more to preventing those decisions than changing the cost matrix alone.

[Prespecified loss and selection](asymmetric-cascade-protocol.md) · [Aggregate results](../reports/asymmetric_cascade/comparison.json) · [Run counts](../reports/asymmetric_cascade/runs.csv) · [Previous cascade](risk-cascade.md)

![Cost, recall and severe errors against the same constrained reference](../reports/asymmetric_cascade/comparison.png)

## Paired comparison at 200 local labels

Each patient receives a final grade. The previous constrained Atto queue refers 458 of 2,288 EyePACS patients, 100 of 500 Tianjin patients and 297 of 1,485 ODIR patients to DINOv3. Neither the membership nor the size of the queue changes. The primary policy can switch a nonreferred Atto grade 1 or 2 to zero. It preserves all severe decisions and therefore cannot reduce the overall severe miss rate. It can turn an existing severe miss into a zero.

These are changes from the unchanged constrained reference with conditional 95% intervals. Costs are per patient. Rate differences use percentage points.

| Site | Asymmetric cost | Zero recall | False zero among 1–4 | False zero among 3–4 |
|---|---:|---:|---:|---:|
| EyePACS | −0.0098 (−0.0122 to −0.0075) | +1.80 (+1.58 to +2.04) | +1.07 (+0.79 to +1.40) | +0.017 (0 to +0.050) |
| Tianjin | −0.0175 (−0.0249 to −0.0110) | +2.57 (+1.82 to +3.45) | +0.87 (+0.49 to +1.32) | +0.286 (degenerate) |
| ODIR | −0.0061 (−0.0088 to −0.0033) | +1.81 (+1.46 to +2.15) | +0.93 (+0.65 to +1.24) | +0.049 (0 to +0.146) |

The 2,000 paired bootstrap draws resample whole patients within each grade and rerank the frozen referral queue. The intervals condition on fitted policies, splits, calibration sets and observed grade counts. They exclude retraining variation and have no multiplicity correction. Tianjin has seven severe patients including just one grade 4. Its severe-to-zero contrast is constant under grade-stratified resampling. The other sites have 121 and 82 severe patients. [ODIR grades](dro-defer.md#new-external-data) are proxies.

Each site passed the lower-cost, higher-recall, unchanged severe-miss and two-point false-zero tests. All failed the separate requirement that the upper endpoint for additional severe-to-zero errors be at most zero. Exact-grade error remained 72.77%, 71.30% and 72.33% respectively. No clinical safety conclusion follows.

## What the rule learns

The frozen graders and projected zero head come from the [prior adaptation study](risk-adaptation.md). Each outer patient fold uses 100 local patients for fitting and 100 different patients for rank calibration and policy selection. The 50-label study uses 25/25. Calibration patients exclude themselves from their rank cutoffs. The held-out fold has no role in setting thresholds or selecting a policy.

- The [research matrix](asymmetric-cascade-protocol.md#research-loss) assigns severe-to-zero errors 12 or 16 units for grades 3 and 4. The older cost assigned five units to every severe miss. These weights are illustrative and have no clinical validation.
- The veto blocks cases above the fitting subset's 75th percentile of normalized Atto entropy. Rules vary the allowable severe probability, the eligible predicted grade and whether two heads must agree.
- Among 21 policies, reject those adding a severe zero on calibration patients or exceeding two percentage points of added false zeros. With fewer than 50 nonzero calibration patients, the latter condition alone permits zero such errors. Without severe calibration cases, keep the reference.
- Compare feasible policies on average cost, false zeros and recovered zeros. Remove dominated policies, then prioritize the lowest asymmetric cost among the remaining choices. Duplicate outcomes can leave multiple policies on the frontier. Selection reuses calibration data, so this is an empirical screen without a conformal guarantee.

| Site | Reference chosen out of 250 | No severe calibration cases | Mean feasible policies | Mean frontier size |
|---|---:|---:|---:|---:|
| EyePACS | 77 | 5 | 16.32 | 6.93 |
| Tianjin | 89 | 55 | 11.68 | 3.41 |
| ODIR | 83 | 0 | 11.32 | 5.06 |

The 250 choices are five folds × ten repetitions × five matched grading seeds. At 50 labels, the rule kept the reference in 216, 241 and 232 choices respectively. Repeated seeds share patients.

## Controls and ablations

All rows report both losses per patient. The three rates are percentages. Extra severe zeros count additional grade 3–4 decisions changed to zero relative to constrained referral over 50 complete evaluation runs, including repeat observations of the same patients. These counts cannot be read as distinct patients. Each run combines all five held-out folds.

### EyePACS

| Policy | Asymmetric | Historical | Zero recall | False zero | Severe to zero | Extra severe zeros |
|---|---:|---:|---:|---:|---:|---:|
| Constrained reference | 1.31530 | 0.77806 | 22.824 | 11.887 | 3.140 | 0 |
| Previous agreement | 1.31091 | 0.77303 | 23.619 | 12.303 | 3.273 | 8 |
| Projected alone | 1.28547 | 0.74707 | 27.760 | 14.695 | 3.504 | 22 |
| Confidence rule | 1.31087 | 0.77399 | 23.434 | 12.098 | 3.190 | 3 |
| Agreement plus entropy | 1.31186 | 0.77422 | 23.430 | 12.199 | 3.240 | 6 |
| Selected, 50 labels | 1.31052 | 0.77288 | 23.664 | 12.428 | 3.190 | 3 |
| **Selected, 200 labels** | 1.30546 | 0.76690 | 24.628 | 12.954 | 3.157 | 1 |
| Without entropy veto | 1.30300 | 0.76416 | 25.055 | 13.111 | 3.190 | 3 |
| Without severe guard | 1.30476 | 0.76628 | 24.722 | 12.996 | 3.157 | 1 |
| Select by historical cost | 1.30549 | 0.76692 | 24.620 | 12.942 | 3.157 | 1 |

### Tianjin

| Policy | Asymmetric | Historical | Zero recall | False zero | Severe to zero | Extra severe zeros |
|---|---:|---:|---:|---:|---:|---:|
| Constrained reference | 1.19920 | 0.76240 | 22.088 | 19.118 | 0.000 | 0 |
| Previous agreement | 1.17796 | 0.74284 | 24.962 | 19.985 | 1.429 | 5 |
| Projected alone | 1.14072 | 0.70684 | 30.495 | 23.206 | 2.857 | 10 |
| Confidence rule | 1.18668 | 0.75224 | 23.571 | 19.500 | 0.000 | 0 |
| Agreement plus entropy | 1.18076 | 0.74620 | 24.440 | 19.618 | 0.857 | 3 |
| Selected, 50 labels | 1.19840 | 0.76188 | 22.165 | 19.132 | 0.000 | 0 |
| **Selected, 200 labels** | 1.18168 | 0.74500 | 24.659 | 19.985 | 0.286 | 1 |
| Without entropy veto | 1.18108 | 0.74332 | 24.912 | 20.206 | 0.857 | 3 |
| Without severe guard | 1.17836 | 0.74144 | 25.258 | 20.353 | 0.857 | 3 |
| Select by historical cost | 1.18148 | 0.74476 | 24.681 | 19.956 | 0.286 | 1 |

### ODIR

| Policy | Asymmetric | Historical | Zero recall | False zero | Severe to zero | Extra severe zeros |
|---|---:|---:|---:|---:|---:|---:|
| Constrained reference | 1.12337 | 0.79017 | 16.277 | 7.185 | 1.220 | 0 |
| Previous agreement | 1.11906 | 0.78300 | 18.043 | 8.470 | 1.220 | 0 |
| Projected alone | 1.09587 | 0.75471 | 23.816 | 11.132 | 1.634 | 17 |
| Confidence rule | 1.11547 | 0.78140 | 18.129 | 8.003 | 1.317 | 4 |
| Agreement plus entropy | 1.12007 | 0.78444 | 17.689 | 8.215 | 1.220 | 0 |
| Selected, 50 labels | 1.12136 | 0.78695 | 17.015 | 7.649 | 1.220 | 0 |
| **Selected, 200 labels** | 1.11728 | 0.78199 | 18.084 | 8.113 | 1.268 | 2 |
| Without entropy veto | 1.11789 | 0.78259 | 17.982 | 8.086 | 1.317 | 4 |
| Without severe guard | 1.11728 | 0.78199 | 18.084 | 8.113 | 1.268 | 2 |
| Select by historical cost | 1.11728 | 0.78197 | 18.089 | 8.116 | 1.268 | 2 |


### What drove the changes

Removing the entropy veto increased extra severe zeros from 1 to 3 on EyePACS, 1 to 3 on Tianjin and 2 to 4 on ODIR. Removing the severe guard and fallback increased the count on Tianjin. Using historical loss for selection gave the same severe counts as the selected policy on all three sites. The explicit severe constraint already removes every policy with a new severe zero on calibration data, so the severe-to-zero weights cannot distinguish the remaining candidates there. The other matrix entries can still influence choices.

The previous agreement rule had 8, 5 and 0 additional severe zeros. The new policy improved on two cohorts and worsened ODIR. The projected-only rule achieved lower costs but exceeded the two-point false-zero allowance on all main cohorts. The ablations are descriptive and do not select a replacement.

## Sensitivity

Halving or doubling only the incremental severe penalty without changing any decisions left the sign of the average cost difference unchanged.

| Site | Half penalty | Prespecified | Double penalty |
|---|---:|---:|---:|
| EyePACS | −0.00986 | −0.00983 | −0.00978 |
| Tianjin | −0.01764 | −0.01752 | −0.01728 |
| ODIR | −0.00615 | −0.00609 | −0.00595 |

On strict EyePACS and strict ODIR, severe-to-zero increased from 3.175% to 3.365% and from 0.984% to 1.115%. Strict Tianjin allowed 50 labels only, and all 250 selections retained the reference. Strict samples overlap the main cohorts. All cohorts informed development. The next priority is independent evaluation with adjudicated severe cases and a separate representative sample for overall calibration.

## Reproduce

Complete the [previous setup](risk-cascade.md#reproduce). The runner checks 1,680 prior seed and repeat confusion matrices. The archive contains 30 reference rows and 4,400 policy rows with aggregate counts. No patient features or predictions are committed. The figure and report test use only published files.

```bash
python -m modules.diabetic_retinopathy.evaluation.compare_asymmetric_cascade
python -m modules.diabetic_retinopathy.evaluation.plot_asymmetric_cascade
python -m pytest -q tests/test_asymmetric_cascade.py tests/test_compare_asymmetric_cascade.py tests/test_asymmetric_reports.py
```

The reserved APTOS test set and inference service were untouched.
