# Learning from two views per eye and both eyes per patient

**Joint training lowered average patient grading error on Atto, with an uncertain effect and more severe undercalls.** Relative to averaging the per-view probabilities, the patient head reduced mean absolute error (MAE) from 0.450 to 0.386 grades in five matched runs. The paired change was **−0.064** (95% patient bootstrap interval −0.176 to +0.052). All five seeds improved. Among 30 severe patients, average undercalls rose from 8.0 to 9.2. On DINOv3 the corresponding MAE change was +0.020 (−0.090 to +0.134).

[Locked protocol](multiview-protocol.md) · [Patient audit](../reports/multiview/audit.json) · [Training records](../reports/multiview/training.json) · [101 evaluation rows](../reports/multiview/runs.csv) · [Paired intervals](../reports/multiview/comparison.json) · [Post hoc referral comparison](../reports/multiview/referral_unit.json)

![Patient mean absolute error and severe undercalls with a single field, two-field pooling, attention and joint supervision](../reports/multiview/comparison.png)

## What data changed?

This is an exploratory follow-up on the same 100 DeepDRiD validation patients used in [independent validation](independent-validation.md). We added supervision from the provider's separate training partition. The 100 evaluation patients contributed no optimization steps or normalization statistics. We kept the original 697 APTOS test images reserved.

- Of 300 training patients, 296 had fields 1 and 2 for each eye. Four records used other field sets and had side inconsistencies. We excluded them before decoding.
- We found no shared patient IDs among eligible records and no exact RGB matches within training or across splits. At perceptual hash distance ≤4, 112 training views were candidates against validation. The prespecified screen removed all four images of each of those 96 patients. This conservative filter uses validation image fingerprints and can change the training distribution. It does not establish duplication. We retained within-training perceptual candidates (251 pairs before screening).
- The resulting 200 training patients contributed 800 images. The 100 evaluation patients contributed 400 images. Eye grades disagreed in 93 training and 45 evaluation patients. The recorded patient grade matched the higher true eye grade for all included records. The evaluation cohort had 30, 20, 20, 20 and 10 patients at grades 0 through 4 respectively.

## Matched comparisons

The two frozen encoders were ConvNeXt V2 Atto and DINOv3 CLS. Each had four training objectives and five seeds, giving 40 trained heads. Training used 30 epochs and batches of up to 32 whole patients. Each classification objective combined cross entropy with squared differences in cumulative grade probabilities.

1. A shared per-image head trained on both fields. Field 1 and field 2 each use one image **per eye** at inference. The late fusion control averages the two probability vectors for each eye before choosing its grade.
2. Mean pooling averages the two hidden embeddings per eye. Attention learns a softmax weight for each of the two fields.
3. The joint model also predicts the patient grade from the mean and coordinate-wise maximum of the two attention-pooled eye representations. The eye and patient losses receive equal weight. Swapping eyes preserves the patient output and swaps the eye predictions. The joint model can also be scored by taking the higher of its two predicted eye grades without retraining.

Except for the explicit patient heads and their referrals, the patient prediction is the higher predicted eye grade. We replayed the earlier models and verified their image-level metrics. We then averaged their final probabilities within each eye and used the same maximum rule. **The earlier published image error and current patient error have different denominators.** Comparing a previous head with a new head also changes training data and supervision. The primary contrast holds the encoder, training cohort and four input views constant.

## Results on 200 eyes and 100 patients

Only the first numeric column is eye-level. Other metrics are patient-level. Misses count true grades 3–4 predicted below 3. Overcalls count the reverse. Cost equals (wrong grades + 4 × misses) / 100 under the earlier experimental weighting. F1 is macro-averaged and QWK is quadratic weighted kappa. Entries average five matched seeds except for the previous teacher ensemble.

| Method | Eye MAE | Patient MAE | Error | F1 | QWK | Misses | Overcalls | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous teacher | 0.865 | 0.940 | 61.0% | 0.313 | 0.604 | 11.0 | 2.0 | 1.050 |
| Previous soft KD | 0.802 | 0.944 | 61.2% | 0.297 | 0.574 | 14.4 | 2.8 | 1.188 |
| Previous confidence referral | 0.836 | 0.968 | 62.4% | 0.291 | 0.577 | 13.4 | 2.4 | 1.160 |
| Previous learned referral | 0.849 | 1.002 | 61.8% | 0.285 | 0.553 | 12.4 | 3.8 | 1.114 |
| Previous direct referral | 0.833 | 0.984 | 62.2% | 0.283 | 0.570 | 12.2 | 3.4 | 1.110 |
| Atto field 1 | 0.618 | 0.510 | 36.2% | 0.588 | 0.744 | 7.6 | 5.6 | 0.666 |
| Atto field 2 | 0.588 | 0.532 | 44.6% | 0.491 | 0.795 | 10.6 | 4.2 | 0.870 |
| Atto mean probabilities | 0.570 | 0.450 | 37.6% | 0.571 | 0.834 | 8.0 | 3.8 | 0.696 |
| Atto mean embeddings | 0.538 | 0.452 | 38.6% | 0.554 | 0.827 | 7.6 | 2.4 | 0.690 |
| Atto attention | 0.578 | 0.560 | 42.6% | 0.517 | 0.746 | 9.8 | 4.2 | 0.818 |
| Atto joint, higher eye grade | 0.575 | 0.526 | 41.2% | 0.531 | 0.769 | 9.8 | 3.2 | 0.804 |
| Atto joint, patient head | 0.575 | 0.386 | 31.4% | 0.623 | 0.839 | 9.2 | 4.2 | 0.682 |
| DINOv3 field 1 | 0.496 | 0.472 | 38.8% | 0.544 | 0.814 | 6.2 | 6.4 | 0.636 |
| DINOv3 field 2 | 0.536 | 0.486 | 43.2% | 0.526 | 0.840 | 9.8 | 4.0 | 0.824 |
| DINOv3 mean probabilities | 0.453 | 0.414 | 37.2% | 0.574 | 0.858 | 9.4 | 3.8 | 0.748 |
| DINOv3 mean embeddings | 0.431 | 0.382 | 35.6% | 0.605 | 0.883 | 9.2 | 3.8 | 0.724 |
| DINOv3 attention | 0.520 | 0.490 | 41.8% | 0.540 | 0.823 | 10.4 | 5.8 | 0.834 |
| DINOv3 joint, higher eye grade | 0.508 | 0.466 | 40.8% | 0.546 | 0.836 | 9.6 | 4.6 | 0.792 |
| DINOv3 joint, patient head | 0.508 | 0.434 | 36.6% | 0.596 | 0.838 | 7.6 | 5.2 | 0.670 |
| Joint, confidence referral | 0.503 | 0.376 | 30.6% | 0.641 | 0.851 | 8.2 | 5.0 | 0.634 |
| Joint, direct severity referral | 0.506 | 0.352 | 29.0% | 0.659 | 0.863 | 6.0 | 5.8 | 0.530 |

- **Combining fields.** On Atto, mean probabilities lowered patient MAE by 0.060 versus field 1 and 0.082 versus field 2. Both paired intervals included zero. DINOv3 mean embeddings gave the lowest eye MAE (0.431). Attention alone increased patient MAE by 0.108 versus mean embeddings on each encoder.
- **Consistency.** The Atto joint patient head disagreed with the higher predicted eye grade for 24.8 patients on average. For 8.0 of them the predictions lay on opposite sides of grade 3. For DINOv3 the counts were 30.8 and 9.0. Using the higher eye grade from the same Atto joint model made its patient MAE worse (0.526). A consistency constraint needs separate evaluation.
- **Whole-patient referral.** We sent all four views of 20 patients to the corresponding DINOv3 joint model. Direct priority adds four times the predicted probability of grades 3–4 to low confidence when the predicted patient grade is below 3. Versus confidence, patient MAE changed by −0.024 (−0.048 to 0.000). Undercalls fell from 8.2 to 6.0 while overcalls rose from 5.0 to 5.8. With direct priority, patient and eye predictions still disagreed across the severe boundary for 7.0 patients on average.

## Does the referral unit explain the gain?

The previous direct policy sent 80 images from 47.4 patients on average. The new joint policy sent 80 images from 20 patients. To isolate grouping we ran a **post hoc** comparison holding each pair of per-image models and their scores fixed. We ranked a group by its highest image priority and replaced all predictions in selected groups. All policies used 80 DINOv3 views. The same probability averaging and higher-eye rule followed replacement.

| Direct priority | Images selected | Patients reached | Patient MAE | Misses | Cost |
|---|---|---:|---:|---:|---:|
| Previous models | 80 individual images | 47.4 | 0.984 | 12.2 | 1.110 |
| Previous models | 40 eyes | 32.4 | 0.964 | 11.8 | 1.102 |
| Previous models | 20 patients | 20.0 | 0.982 | 13.0 | 1.142 |
| New per-image heads | 80 individual images | 48.0 | 0.400 | 6.4 | 0.606 |
| New per-image heads | 40 eyes | 32.4 | 0.394 | 7.6 | 0.650 |
| New per-image heads | 20 patients | 20.0 | 0.410 | 7.6 | 0.662 |

Grouping referrals by patient alone did not consistently reduce errors. The much larger change relative to the previous study was already visible in models trained per image with new local labels. These experiments cannot attribute that change to a single training choice.

## Limits and reproduction

Intervals use 2,000 paired patient resamples, preserving both eyes, with matched seed differences averaged within each draw. Intervals condition on fitted models. Secondary comparisons are unadjusted. The local training cohort is small and screen-dependent. A new multi-view cohort is needed for confirmation. No human review was observed and no model was deployed.

First reproduce the [independent evaluation](independent-validation.md#reproduce) and its local model caches. Credit to the [DeepDRiD team](https://github.com/deepdrdoc/DeepDRiD/tree/56d8af71319803150d0e7b90533e0918c7bf85ee/regular_fundus_images) for the training and validation data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We resized RGB to 224 × 224 with Lanczos. Images, per-patient features, identifiers and trained weights stay local.

```bash
python -m modules.diabetic_retinopathy.training.multiview_download
python -m modules.diabetic_retinopathy.training.multiview_data
python -m modules.diabetic_retinopathy.training.multiview
python -m modules.diabetic_retinopathy.evaluation.compare_multiview
python -m modules.diabetic_retinopathy.evaluation.referral_unit
python -m modules.diabetic_retinopathy.evaluation.plot_multiview
python -m pytest -q
```

Only the aggregate comparison JSON is needed to regenerate the chart.
