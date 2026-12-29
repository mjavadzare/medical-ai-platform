# Does training on altered images improve transfer to EyePACS?

**The primary model improved grade-zero recall from 10.86% to 14.70%, but most grade-zero patients still received the wrong grade.** It missed 8.6 fewer severe cases and made 70.8 more severe overcalls per 2,288 patients on average. The simpler geometry arm achieved the highest grade-zero recall under the same router, at 18.18%. Neither result justifies replacing the reference model for deployment.

[Protocol before training](robust-grading-protocol.md) · [Training audit](../reports/robust_grading/training.json) · [Per-seed comparisons](../reports/robust_grading/comparison.csv) · [Intervals and confusion matrices](../reports/robust_grading/comparison.json) · [Stress results](../reports/robust_grading/stress.csv)

![EyePACS grade-zero recall, severe miss rate, overcall rate and weighted cost under six training conditions](../reports/robust_grading/comparison.png)

## Main comparison

All policies in this table use the original patient-only router, with 458 whole patients referred to DINOv3. The 2,288 EyePACS patients include 1,615 with grade 0 and 121 with grade 3 or 4. A miss is a true grade 3–4 predicted below 3. An overcall is the reverse. Counts are means of five matched training runs. Cost is the number of wrong grades plus four times the number of severe misses, divided by patient count. MAE is in grade units.

| Training | Grade-zero recall | Grade error | Misses / 121 | Overcalls / 2,167 | Cost | MAE |
|---|---:|---:|---:|---:|---:|---:|
| Original | 10.86% | 81.11% | 42.0 | 256.6 | 0.8845 | 1.252 |
| Resolution | 11.96% | 80.85% | 33.2 | 406.4 | 0.8665 | 1.311 |
| Frame geometry | 18.18% | 76.14% | 41.0 | 291.4 | 0.8330 | 1.232 |
| Interpolation | 11.55% | 80.83% | 42.8 | 261.6 | 0.8831 | 1.251 |
| Mixture | 14.75% | 78.36% | 33.4 | 321.6 | 0.8420 | 1.258 |
| Mixture + consistency | 14.70% | 78.23% | 33.4 | 327.4 | 0.8406 | 1.262 |

**Mixture with consistency versus original training** was the [primary contrast](https://github.com/mjavadzare/medical-ai-platform/commit/0ab3777). Grade-zero recall improved in all five seeds, by 3.84 percentage points on average (paired 95% interval +2.98 to +4.78). Exact grade error decreased by 2.88 points (−3.79 to −2.00). Cost fell by 0.0439 (−0.0581 to −0.0294), while MAE increased slightly.

The severe miss rate declined by 7.11 points (−11.74 to −2.81). The overcall rate increased by 3.27 points (+2.60 to +3.99). The penalty for a severe miss makes the cost sensitive to this tradeoff. Even with consistency, both graders were simultaneously wrong on 76.9% of grade-zero patients, down from 78.0%.

**What did consistency add?** Relative to the same mixture without the penalty, the recall difference was −0.05 points (−0.32 to +0.28) and cost changed by −0.0013 (−0.0052 to +0.0024). Both variants missed 33.4 severe patients. The consistency arm made 5.8 more overcalls. The evidence for an additional benefit from the penalty is weak.

## Geometry and stricter screening

The geometry-only result prompted a **post hoc** paired analysis. Compared with original training, grade-zero recall increased by 7.32 points (+6.32 to +8.43). Cost decreased by 0.0515 (−0.0674 to −0.0359). Compared with the primary model, geometry had 7.6 more severe misses and 36.0 fewer overcalls. Its cost difference of −0.0076 had an interval spanning zero (−0.0204 to +0.0045).

The [strict subset](patient-external.md#screening-and-sensitivity) excludes internal perceptual candidates and retains 1,216 patients, including 871 grade-zero and 63 severe patients. Patient-only recall rose from 12.01% to 14.40% with the primary model (+2.39 points, +1.29 to +3.47). Its cost decreased by 0.0214 (−0.0393 to −0.0043). The severe miss rate change was uncertain (−2.86 points, −8.89 to +2.86). Geometry reached 15.94% recall, but its cost difference from original training was uncertain (−0.0150, −0.0337 to +0.0049).

## Prior policies on the same EyePACS patients

These are costs per patient for three training conditions. The last two columns use mixture with consistency. Standalone Atto and DINOv3 process zero and all patients with DINOv3 respectively. Every other row uses 458 referrals. These are descriptive comparisons.

| Policy | Original cost | Geometry cost | Mixture + consistency cost | Misses | Overcalls |
|---|---:|---:|---:|---:|---:|
| Patient-only | 0.8845 | 0.8330 | 0.8406 | 33.4 | 327.4 |
| Direct severity | 0.8928 | 0.8410 | 0.8498 | 35.0 | 317.4 |
| Low confidence | 0.9085 | 0.8523 | 0.8653 | 46.4 | 245.0 |
| Full disagreement | 0.8884 | 0.8358 | 0.8431 | 38.4 | 278.6 |
| Eye summaries | 0.8855 | 0.8338 | 0.8429 | 35.2 | 323.6 |
| All conflicts first | 0.8966 | 0.8390 | 0.8455 | 38.0 | 262.4 |
| Severe eye warning first | 0.8914 | 0.8419 | 0.8450 | 32.8 | 329.2 |
| Atto alone | 0.8935 | 0.8299 | 0.8624 | 48.2 | 307.2 |
| DINOv3 alone | 0.8878 | 0.9319 | 0.8768 | 49.2 | 116.6 |

The geometry change affected the two models differently. Standalone Atto grade-zero recall rose from 11.02% to 19.36%, while standalone DINOv3 fell from 12.76% to 5.41%. A useful follow-up would test different augmentation schedules for each encoder on a fresh cohort. Keep the current policies as research comparators.

## Does the improvement survive the earlier image stress tests?

The table shows grade-zero recall under patient-only referral, averaged across both single-field runs on the same 100 DeepDRiD validation patients. The denominator is 30 grade-zero patients. The [aggregate report](../reports/robust_grading/stress.json) covers all training arms and policies.

| DeepDRiD single-field input | Original | Geometry | Mixture | Mixture + consistency |
|---|---:|---:|---:|---:|
| Clean | 94.0% | 91.7% | 95.0% | 95.3% |
| Shrink and pad | 70.0% | 88.7% | 93.3% | 94.3% |
| Shrink and restore | 63.3% | 62.3% | 89.7% | 90.7% |
| Lower contrast | 96.3% | 94.0% | 95.7% | 96.3% |
| Lower contrast, shrink and pad | 70.3% | 91.0% | 93.0% | 93.7% |

Under downsampling and restoration, the primary model reduced cost from 0.831 to 0.689. On clean **two-field** DeepDRiD, its cost instead rose from 0.514 to 0.580 (change +0.066, −0.030 to +0.132), and mean severe misses rose from 5.4 to 6.6. The large synthetic robustness gains did not carry over at the same scale to EyePACS.

## How the comparison works

This follows the [domain shift failure analysis](domain-failure.md). DeepDRiD validation and EyePACS informed the choice of transformations. Treat both as reused evaluation cohorts. The five seeds are matched training runs. The stricter EyePACS subset overlaps the main sample. Neither provides independent confirmation of a new method.

**Training.** We reconstructed the same 200 screened DeepDRiD patients and checked the byte digest of all 800 resized views, the label order and the prior overlap screen. Atto and DINOv3 stayed frozen. We reproduced all ten original joint heads and trained 50 new ones. Each head retains the clean training normalization, attention over fields, bilateral patient representation and ordinal supervision of both eyes and the patient. The unchanged 30-epoch training schedule uses the same minibatches and optimizer steps. The paired arms evaluate two inputs per update. Feature extraction and training cost increase. The inference architecture stays fixed.

- **Resolution** downsamples the original 224-pixel image to 128, 160 or 192 pixels by area interpolation and restores the original size with bilinear interpolation.
- **Frame geometry** fits the entire native image on a black 224-pixel canvas. The sides range from 160 to 216 pixels and differ by at most 24. Placement varies and no part of the input is cut away. This also changes effective resolution.
- **Interpolation** uses bilinear, bicubic or box filtering in place of Lanczos for resizing the native frame to 224 pixels.
- **Mixture** cycles the transformed half of each update through the three families. Every patient sees ten epochs of each. Transform parameters are fixed per patient and family, shared across eyes, fields, training seeds and encoders.
- **Mixture with consistency** adds the mean of the eye and patient Jensen–Shannon divergences between the clean and transformed distributions, with weight one. This was the primary arm specified in the [protocol](robust-grading-protocol.md).

**Evaluation.** The grading target is the maximum labeled eye grade. We held all referral coefficients fixed. The patient-only rule ranks estimated referral benefit using the compact model's patient probabilities and functions of them. The direct rule increases uncertainty priority by four times severe probability when the patient prediction is below 3. DINOv3 replaces all three predictions for the selected patients. Both rules rerank the full cohort for each model and seed. EyePACS has one photograph per eye. Repeating its embedding implements unit field attention. We did not fit or calibrate using EyePACS.

We repeated the previous [stress tests](domain-stress-plan.md) on the 100 DeepDRiD validation patients. Both single-field runs retain the same patients. We checked every altered embedding against its previous fingerprint. The clean two-field results use twice as many images per referral. No human decisions, serving changes or reserved APTOS test outcomes enter these comparisons.

**Uncertainty.** For the patient-only arm, we resampled whole patients within each true grade 2,000 times (seed 42), sharing draws across training methods and seeds. We reranked the queue at fixed capacity in each draw and averaged paired seed differences. Percentile intervals condition on these fitted models and observed grade counts. Secondary analyses have no adjustment for multiple comparisons. The paired JSON uses proportions for recall, errors, severe misses among grades 3–4 and overcalls among grades 0–2. The CSV uses counts for misses and overcalls.

## Reproduce

Complete the [previous setup](domain-failure.md#reproduce) first. Keep the original image caches, feature files, model weights and trained router records locally. The chart can be drawn using only the comparison JSON.

```bash
python -m modules.diabetic_retinopathy.training.robust_data
python -m modules.diabetic_retinopathy.evaluation.robust_stress
python -m modules.diabetic_retinopathy.training.train_robust
python -m modules.diabetic_retinopathy.evaluation.compare_robust
python -m modules.diabetic_retinopathy.evaluation.plot_robust
python -m pytest -q
```
