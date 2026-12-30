# Domain-robust knowledge distillation

**Combined distillation reduced standalone Atto cost in all five seeds on each cohort. Severe overcalls increased on both cohorts, and student uncertainty moved further from the teacher.** This is an exploratory comparison on two previously examined datasets. Neither result justifies changing the deployed model.

The [prespecified comparison](domain-kd-protocol.md) uses the frame-heavy Atto from [encoder-specific training](encoder-specific.md) as the control. The outcome is the worse of the two reference eye grades. Cost equals the number of wrong patient grades plus four times the number of severe misses, divided by the patient count. A miss is a true grade 3–4 predicted below 3. An overcall is a true grade 0–2 predicted as grade 3–4.

| Standalone Atto | Previous cost | Combined cost | Paired difference (95% interval) | Seeds with lower cost |
|---|---:|---:|---:|---:|
| EyePACS | 0.8470 | 0.7872 | −0.0599 (−0.0788 to −0.0406) | 5/5 |
| Tianjin | 0.8768 | 0.8440 | −0.0328 (−0.0528 to −0.0128) | 5/5 |

![Change in cost, grade-zero recall, severe miss rate and overcall rate with paired 95% intervals](../reports/domain_kd/comparison.png)

## EyePACS

The 2,288 patients include 1,615 with grade 0 and 121 with grade 3 or 4. In both training tables the first five metrics describe Atto alone. The last column shows cost with the frozen patient-only rule referring the top fifth to DINOv3. Counts are averages of five matched runs.

| Training | Grade-zero recall | Wrong grade | Severe misses | Severe overcalls | Atto cost | Referral cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | 11.02% | 81.10% | 47.2 | 250.2 | 0.8935 | 0.8845 |
| Geometry | 19.36% | 74.91% | 46.2 | 286.4 | 0.8299 | 0.8330 |
| Interpolation | 11.63% | 80.85% | 49.0 | 259.8 | 0.8941 | 0.8831 |
| Mixture + consistency | 14.70% | 77.81% | 48.2 | 307.2 | 0.8624 | 0.8406 |
| Encoder-specific | 16.46% | 76.73% | 45.6 | 325.2 | 0.8470 | 0.8330 |
| Extra ordinal loss on labels | 15.85% | 77.28% | 43.4 | 335.2 | 0.8487 | 0.8351 |
| Clean soft targets | 18.18% | 77.07% | 24.2 | 519.6 | 0.8130 | 0.8108 |
| Consensus | 21.85% | 74.67% | 24.8 | 528.0 | 0.7900 | 0.7868 |
| Consensus + features | 22.18% | 74.34% | 25.2 | 522.6 | 0.7875 | 0.7874 |
| Consensus + ordinal | 21.86% | 74.81% | 24.6 | 535.4 | 0.7911 | 0.7889 |
| Consensus + uncertainty | 22.12% | 74.41% | 24.8 | 530.2 | 0.7874 | 0.7856 |
| **Combined** | 21.91% | 74.55% | 23.8 | 534.6 | 0.7872 | 0.7891 |

The combined student missed 21.8 fewer severe patients on average and made 209.4 additional severe overcalls. The miss rate fell by 18.02 percentage points (95% interval −23.80 to −12.23), while the overcall rate rose by 9.66 points (+8.52 to +10.78). Each overcall already counts as a wrong grade. As a post hoc sensitivity check, adding a further penalty of about 0.65 per overcall would erase the mean cost advantage here (137 fewer weighted errors divided by 209.4 additional overcalls). These weights are experimental choices.

## Tianjin

The 500 patients include 364 with grade 0 and only seven with grade 3 or 4.

| Training | Grade-zero recall | Wrong grade | Severe misses | Severe overcalls | Atto cost | Referral cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.24% | 83.20% | 5.2 | 28.2 | 0.8736 | 0.8044 |
| Geometry | 2.42% | 83.64% | 3.4 | 49.0 | 0.8636 | 0.8364 |
| Interpolation | 5.66% | 82.00% | 5.4 | 27.2 | 0.8632 | 0.7876 |
| Mixture + consistency | 2.86% | 84.12% | 4.4 | 33.6 | 0.8764 | 0.8340 |
| Encoder-specific | 2.58% | 84.00% | 4.6 | 33.4 | 0.8768 | 0.8176 |
| Extra ordinal loss on labels | 2.20% | 83.72% | 4.8 | 30.6 | 0.8756 | 0.8124 |
| Clean soft targets | 5.33% | 82.40% | 4.0 | 36.8 | 0.8560 | 0.7976 |
| Consensus | 7.14% | 81.04% | 4.0 | 39.8 | 0.8424 | 0.7844 |
| Consensus + features | 6.87% | 81.20% | 4.0 | 43.8 | 0.8440 | 0.7780 |
| Consensus + ordinal | 7.53% | 80.96% | 4.0 | 41.2 | 0.8416 | 0.7836 |
| Consensus + uncertainty | 7.25% | 81.00% | 4.0 | 40.8 | 0.8420 | 0.7796 |
| **Combined** | 7.58% | 81.20% | 4.0 | 45.8 | 0.8440 | 0.7760 |

Grade-zero recall rose by 5.00 percentage points (+3.24 to +7.03). Only 27.6 of 364 grade-zero cases received the correct grade on average. Severe misses fell by 0.6 and overcalls rose by 12.4. The paired interval for the change in severe miss rate reached zero. Mean absolute grade error increased from 1.263 to 1.283 despite fewer exact grade errors. The seven severe patients cannot support a reliable conclusion on severe misses.

## What transferred?

The four-input consensus alone reduced cost relative to clean soft targets on both cohorts. The three additional losses changed the observed consensus cost by −0.0028 on EyePACS and +0.0016 on Tianjin when combined. Their incremental value remains uncertain. The label-only control showed little change. The individual variants are descriptive comparisons.

| Cohort and Atto training | Teacher agreement | Teacher-correct zeros retained | Uncertainty gap | Brier score |
|---|---:|---:|---:|---:|
| EyePACS, encoder-specific | 43.90% | 24.85% | 0.1873 | 1.2510 |
| EyePACS, combined | 45.20% | 42.22% | 0.2095 | 1.1373 |
| Tianjin, encoder-specific | 14.52% | 2.75% | 0.1818 | 1.4132 |
| Tianjin, combined | 17.52% | 8.88% | 0.2293 | 1.2138 |

Agreement compares the two predicted grades on every patient. Retention divides the number of grade-zero cases correctly classified by both models by the number correctly classified by DINOv3, pooling counts over seeds. Uncertainty gap is the mean absolute difference between the models' one-minus-maximum probabilities. The multiclass Brier score averages the sum of squared probability errors against the one-hot reference. Lower is better for both. The improved Brier score concerns the reference labels. The larger uncertainty gap indicates that the specific uncertainty-preservation hypothesis was unsupported.

## Does referral help?

These rows use the combined student and the same full-data DINOv3 fallback. Under the patient-only rule, cost differences against encoder-specific training were −0.0440 (−0.0602 to −0.0283) on EyePACS and −0.0416 (−0.0632 to −0.0180) on Tianjin.

| Cohort | Atto | Patient-only | Direct severity | Uniform expectation | DINOv3 on all |
|---|---:|---:|---:|---:|---:|
| EyePACS | 0.7872 | 0.7891 | 0.7927 | 0.7995 | 0.8490 |
| Tianjin | 0.8440 | 0.7760 | 0.7672 | 0.7610 | 0.4288 |

Patient-only and direct referral send exactly 458 or 100 patients, respectively by cohort. Uniform cost is the exact expectation for random referral of that many patients, weighting standalone costs by the fractions kept and referred. DINOv3 on all patients uses about five times as many DINOv3 evaluations. The frozen patient-only rule did slightly worse than Atto alone on EyePACS and worse than uniform expectation on Tianjin. On Tianjin the full teacher still reached 79.84% grade-zero recall versus 7.58% for the combined student. The earlier transfer problem persists.

## Training and evaluation

The [protocol commit](https://github.com/mjavadzare/medical-ai-platform/commit/52f4fee) preceded fitting. Both backbones stayed frozen. We reused the [screened DeepDRiD training patients and perturbations](robust-grading.md). Neither evaluation cohort supplied training examples, calibration labels or early stopping criteria.

1. For each of five seeds, fit five DINOv3 heads on four folds of 160 patients using the filter-heavy schedule. Fit normalization on those same patients. Keep both eyes, both fields and all variants of each held-out patient together. Predict both eyes and the patient on clean, reduced-resolution, altered-frame and alternative-interpolation features.
2. Reproduce five supervised Atto checkpoints exactly. Train seven additional variants per seed, keeping the 30-epoch frame-heavy schedule and the original supervised objective on paired inputs. Apply each soft target to both student inputs. At temperature 2, average teacher probabilities across the selected conditions and minimize teacher-to-student KL multiplied by four. Eye and patient objectives each receive half the weight.
3. For feature matching, compare centered cosine similarity matrices across patients in each minibatch. Average frozen DINOv3 features across conditions, fields and eyes, and Atto hidden features across fields and eyes for each student input. This avoids comparing hidden coordinates from different fitted teacher heads. For ordinal matching use the temperature-one consensus cumulative probabilities at the four grade boundaries, with weights 2, 1, 2, 1 and twice the weighted mean squared error. The hard control uses the same term on true labels without any teacher loss. Uncertainty matching uses squared error against one minus the largest consensus probability at temperature one. The combined method adds all three terms to consensus distillation. No extra teacher features are needed at student inference.
4. Use the original screening, single-field handling and referral simulations from [EyePACS and Tianjin](encoder-specific.md). All new variants and the encoder-specific control use the same filter-heavy DINOv3 fallback fitted on all 200 source patients. Earlier controls retain their respective fallbacks. We verified 400 historical rows exactly and published 960 rows across the four samples, 12 conditions, four policies and five seeds.

Each of 2,000 paired bootstrap draws preserves observed grade counts and resamples complete patients. We share draws across seeds, methods and policies, rerank referrals each time and average seed differences. Intervals condition on the fitted heads and grade counts. Overlapping strict screens retained 1,216 EyePACS patients and 108 Tianjin patients. Standalone cost differences were −0.0480 (−0.0757 to −0.0216) and −0.0519 (−0.0944 to −0.0167), respectively. The strict Tianjin subset has one severe patient. Secondary comparisons have no multiplicity adjustment. The 697 reserved APTOS test outcomes and demo were untouched.

For the next experiment, keep consensus as a simple comparison. Test whether training with an explicit limit on severe overcalls can preserve the reduction in severe misses. Fix any tradeoff using source data and confirm on a fresh cohort with more severe cases.

## Reproduce

Complete the [encoder-specific setup](encoder-specific.md#reproduce) including private feature caches and historical checkpoints. Only aggregated results and fingerprints are tracked. The plot and report checks can run from those files.

```bash
python -m modules.diabetic_retinopathy.training.domain_teacher
python -m modules.diabetic_retinopathy.training.domain_kd
python -m modules.diabetic_retinopathy.evaluation.compare_domain_kd
python -m modules.diabetic_retinopathy.evaluation.plot_domain_kd
python -m pytest -q
```

[Teacher audit](../reports/domain_kd/teacher.json) · [Student fingerprints](../reports/domain_kd/training.json) · [Per-seed results](../reports/domain_kd/runs.csv) · [Transfer metrics and paired intervals](../reports/domain_kd/comparison.json)
