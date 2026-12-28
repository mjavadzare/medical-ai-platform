# Which frozen encoder improves retinal grading?

**DINOv3 ViT-S/16 with its class token, mixed augmentation, consistency and cost-sensitive loss** is the new research reference. Five of the 30 new unscaled configurations met the [selection criteria](foundation-protocol.md). This one had the highest mean macro F1 among those five. It also had the lowest mean grade ≥2 probability drift of all 86 configurations.

**DINOv2 ViT-S/14 with patch averaging and width weighting** achieved the highest observed macro F1 (0.6415) and worst-group recall (37.50%). Its probability drift exceeded the previous reference at both grade boundaries. Neither model has been evaluated on the reserved test set or deployed.

![Five-seed macro F1 across representations and paired changes from ResNet50](../reports/shortcut_mitigation/foundation/comparison.png)

## Matched comparison

The primary comparison changes the frozen features while holding the mixed cross-entropy (CE) recipe fixed. DINOv2 CLS reached 0.6227 macro F1 and DINOv3 CLS reached 0.6219, against 0.5993 for ResNet50. All five paired 95% intervals for the F1 change included zero. All four transformer readouts reduced grade ≥2 drift, with paired intervals below zero.

The [previous study](ordinal-severity.md) provided 250 heads. We fitted 180 more, including 30 scale controls. Every mean uses the same five seeds. Each run used 2,229 primary training images and the same 560 validation images, including 69 grades 3–4. The 697 Grouped v2 test images remain reserved.

- **MAE** measures absolute grade error. **QWK** measures quadratic weighted agreement. **AP3** uses average precision for grades 3–4. **AUROC2** ranks grades 2–4 against 0–1.
- **Worst recall** averages the minimum exact-grade recall over ten grade-by-width cells per seed. The smallest cell has eight images.
- **Drift2 and Drift3** measure mean absolute changes in summed probabilities of grades ≥2 and ≥3, in percentage points (pp). They average two interventions, gray exterior fill on 530 eligible images and scaling on all 560. Scaling can remove fine detail.

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 0.5993 | 0.2857 | 0.6960 | 0.9713 | 0.8441 | 25.00 | 4.47 | 3.64 |
| ConvNeXt V2 Atto | 0.5931 | 0.3150 | 0.6574 | 0.9703 | 0.8218 | 26.39 | 4.73 | 4.58 |
| DINOv2 CLS | 0.6227 | 0.2714 | 0.7270 | 0.9713 | 0.8591 | 25.83 | 3.58 | 3.19 |
| DINOv2 patch mean | 0.6141 | 0.2868 | 0.7341 | 0.9727 | 0.8548 | 35.57 | 3.49 | 3.32 |
| DINOv3 CLS | 0.6219 | 0.2850 | 0.7368 | 0.9712 | 0.8458 | 25.00 | 2.86 | 2.81 |
| DINOv3 patch mean | 0.5713 | 0.3079 | 0.6900 | 0.9689 | 0.8316 | 12.50 | 3.08 | 2.90 |

## Why the reference changed

The selection rule also considered other training recipes. The following differences compare the selected DINOv3 head with both the previous research reference and a ResNet50 trained with the same cost-sensitive loss. Negative drift differences mean greater stability. Intervals use 1,000 grade-by-width stratified bootstrap resamples paired across methods and seeds.

| Endpoint | DINOv3 minus ResNet50 mixed CE [95% interval] | DINOv3 minus ResNet50 mixed cost [95% interval] |
| --- | ---: | ---: |
| Macro F1 | +0.0365 [−0.0225, +0.0954] | +0.0272 [−0.0321, +0.0866] |
| MAE | −0.0061 [−0.0475, +0.0343] | −0.0014 [−0.0457, +0.0411] |
| AP3 | +0.0408 [−0.0357, +0.1159] | +0.0369 [−0.0400, +0.1126] |
| Drift2 (pp) | −1.65 [−2.10, −1.22] | −1.60 [−2.08, −1.16] |
| Drift3 (pp) | −0.63 [−1.02, −0.24] | −0.84 [−1.25, −0.43] |

The clearest improvement was stability under the two interventions. The grade error and severity ranking intervals allow both gains and losses. The other qualifying heads used DINOv2 CLS with mixed CE or mixed cost, DINOv2 patch mean with mixed cost, and DINOv3 CLS with mixed CE.

**Severity errors deserve separate review.** With argmax grading, the mean count of grade 3–4 images assigned below 3 fell from 38.8 to 27.2 out of 69. The number assigned below 2 increased from 4.2 to 5.2. Using the [five-fold threshold analysis](ordinal-protocol.md), grade ≥3 sensitivity rose from 62.90% to 68.99% while achieved specificity fell from 95.11% to 94.75%. These operating points use internal validation folds only. They do not establish a safe screening threshold.

### Selected prior and new configurations

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · background | 0.6149 | 0.2804 | 0.6980 | 0.9714 | 0.8527 | 31.58 | 6.01 | 7.36 |
| ResNet50 · width weighting | 0.6127 | 0.2725 | 0.6945 | 0.9723 | 0.8544 | 26.32 | 7.16 | 7.98 |
| ResNet50 · fixed equal groups | 0.6102 | 0.3043 | 0.6910 | 0.9712 | 0.8452 | 36.84 | 8.12 | 9.07 |
| ResNet50 · GroupDRO η 0.05 | 0.6130 | 0.2986 | 0.6908 | 0.9696 | 0.8463 | 33.33 | 8.64 | 9.34 |
| ResNet50 · mixed CDF² | 0.6015 | 0.2961 | 0.7089 | 0.9721 | 0.8385 | 15.79 | 4.35 | 3.82 |
| ResNet50 · mixed cost | 0.6085 | 0.2811 | 0.6999 | 0.9715 | 0.8497 | 31.10 | 4.42 | 3.85 |
| DINOv2 patch mean · width weighting | 0.6415 | 0.2721 | 0.7185 | 0.9718 | 0.8631 | 37.50 | 5.07 | 5.90 |
| DINOv2 patch mean · original CE | 0.6356 | 0.2807 | 0.7439 | 0.9723 | 0.8555 | 33.33 | 5.34 | 6.29 |
| DINOv3 CLS · mixed cost | 0.6357 | 0.2796 | 0.7368 | 0.9713 | 0.8527 | 32.50 | 2.82 | 3.00 |

## Does the representation still encode framing?

Yes. An exploratory ridge classifier trained on original training features recovered three field-width bins on validation images. Balanced accuracy reached 98.43% for DINOv3 CLS and 92.07% for ResNet50. A probe can recover information a grading head may use only weakly. Lower drift alone cannot establish that a shortcut has been removed.

| Representation | Dimensions | Width probe balanced accuracy | Centered training RMS norm |
| --- | ---: | ---: | ---: |
| ResNet50 | 2,048 | 92.07% | 6.81 |
| ConvNeXt V2 Atto | 320 | 97.39% | 15.78 |
| DINOv2 CLS | 384 | 96.95% | 18.87 |
| DINOv2 patch mean | 384 | 99.53% | 12.86 |
| DINOv3 CLS | 384 | 98.43% | 3.82 |
| DINOv3 patch mean | 384 | 99.62% | 2.17 |

### Scale controls

We centered features and normalized the root mean squared feature norm to 10 using original training data only. With the same mixed CE loss, DINOv2 patch mean rose from 0.6141 to 0.6288 macro F1, overtaking DINOv2 CLS by 0.0012. This sensitivity to preprocessing limits generalizations about the best pooling method. The six controls were excluded from selection.

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 0.5911 | 0.2893 | 0.6703 | 0.9715 | 0.8440 | 18.95 | 4.59 | 4.46 |
| ConvNeXt V2 Atto | 0.5947 | 0.3179 | 0.6511 | 0.9710 | 0.8211 | 28.33 | 4.88 | 4.83 |
| DINOv2 CLS | 0.6276 | 0.2768 | 0.7216 | 0.9717 | 0.8543 | 30.00 | 3.50 | 3.69 |
| DINOv2 patch mean | 0.6288 | 0.2764 | 0.7234 | 0.9734 | 0.8627 | 35.83 | 3.53 | 4.02 |
| DINOv3 CLS | 0.6204 | 0.2825 | 0.7177 | 0.9710 | 0.8532 | 15.00 | 3.25 | 3.56 |
| DINOv3 patch mean | 0.5879 | 0.3121 | 0.7183 | 0.9695 | 0.8323 | 30.00 | 3.39 | 3.51 |

## CPU cost and cache checks

A local Windows run used an AMD Ryzen 5 5500U, four PyTorch threads, batch size one and 224 × 224 inputs. Each encoder had ten warmups and 50 timed calls on one preprocessed training image. The measurements include feature pooling and exclude image loading, the grading head and API overhead. Both transformer readouts share the forward pass. The first 16 original training outputs matched the cache exactly for each encoder. See [timing and parity records](../reports/shortcut_mitigation/foundation/cpu.json).

| Encoder | Parameters | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| ResNet50 | 23,508,032 | 85.56 | 104.52 |
| ConvNeXt V2 Atto | 3,387,400 | 24.52 | 30.07 |
| DINOv2 ViT-S/14 | 21,628,800 | 107.38 | 118.80 |
| DINOv3 ViT-S/16 | 21,586,944 | 92.43 | 103.48 |

## Complete matched results

Each table includes the six training recipes plus the scale control. Training records contain per-seed loss histories and confusion matrices. The original ResNet50 runs are linked from the [ordinal report](ordinal-severity.md). The [comparison JSON](../reports/shortcut_mitigation/foundation/comparison.json) includes all 86 sets of means, per-seed results for the 36 new configurations and the paired intervals. Its `primary` and `drift3` values are fractions.

<details>
<summary>ResNet50</summary>

[Scale control](../reports/shortcut_mitigation/foundation/resnet50.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.5982 | 0.2886 | 0.6923 | 0.9727 | 0.8470 | 22.63 | 7.49 | 8.52 |
| Width weighting | 0.6127 | 0.2725 | 0.6945 | 0.9723 | 0.8544 | 26.32 | 7.16 | 7.98 |
| Background | 0.6149 | 0.2804 | 0.6980 | 0.9714 | 0.8527 | 31.58 | 6.01 | 7.36 |
| Mixed CE | 0.5993 | 0.2857 | 0.6960 | 0.9713 | 0.8441 | 25.00 | 4.47 | 3.64 |
| Mixed cost | 0.6085 | 0.2811 | 0.6999 | 0.9715 | 0.8497 | 31.10 | 4.42 | 3.85 |
| Mixed CDF² | 0.6015 | 0.2961 | 0.7089 | 0.9721 | 0.8385 | 15.79 | 4.35 | 3.82 |
| Scaled mixed CE | 0.5911 | 0.2893 | 0.6703 | 0.9715 | 0.8440 | 18.95 | 4.59 | 4.46 |

</details>

<details>
<summary>ConvNeXt V2 Atto</summary>

[Training records](../reports/shortcut_mitigation/foundation/convnextv2.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.5939 | 0.3136 | 0.6714 | 0.9668 | 0.8328 | 25.00 | 9.16 | 9.25 |
| Width weighting | 0.6084 | 0.3136 | 0.6748 | 0.9655 | 0.8269 | 34.17 | 8.65 | 8.70 |
| Background | 0.5790 | 0.3268 | 0.6505 | 0.9670 | 0.8238 | 27.19 | 6.16 | 6.24 |
| Mixed CE | 0.5931 | 0.3150 | 0.6574 | 0.9703 | 0.8218 | 26.39 | 4.73 | 4.58 |
| Mixed cost | 0.5936 | 0.3129 | 0.6609 | 0.9706 | 0.8288 | 26.67 | 4.62 | 4.81 |
| Mixed CDF² | 0.5976 | 0.3050 | 0.6617 | 0.9712 | 0.8373 | 25.00 | 4.70 | 4.64 |
| Scaled mixed CE | 0.5947 | 0.3179 | 0.6511 | 0.9710 | 0.8211 | 28.33 | 4.88 | 4.83 |

</details>

<details>
<summary>DINOv2 CLS</summary>

[Training records](../reports/shortcut_mitigation/foundation/dinov2_cls.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.6101 | 0.2864 | 0.7234 | 0.9719 | 0.8539 | 25.00 | 4.71 | 4.35 |
| Width weighting | 0.6017 | 0.2986 | 0.7202 | 0.9722 | 0.8465 | 26.67 | 4.00 | 4.32 |
| Background | 0.6026 | 0.2889 | 0.7310 | 0.9696 | 0.8474 | 22.50 | 4.51 | 3.86 |
| Mixed CE | 0.6227 | 0.2714 | 0.7270 | 0.9713 | 0.8591 | 25.83 | 3.58 | 3.19 |
| Mixed cost | 0.6233 | 0.2732 | 0.7304 | 0.9715 | 0.8618 | 29.17 | 3.50 | 3.34 |
| Mixed CDF² | 0.6220 | 0.2675 | 0.7349 | 0.9715 | 0.8653 | 15.26 | 3.47 | 3.06 |
| Scaled mixed CE | 0.6276 | 0.2768 | 0.7216 | 0.9717 | 0.8543 | 30.00 | 3.50 | 3.69 |

</details>

<details>
<summary>DINOv2 patch mean</summary>

[Training records](../reports/shortcut_mitigation/foundation/dinov2_patch.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.6356 | 0.2807 | 0.7439 | 0.9723 | 0.8555 | 33.33 | 5.34 | 6.29 |
| Width weighting | 0.6415 | 0.2721 | 0.7185 | 0.9718 | 0.8631 | 37.50 | 5.07 | 5.90 |
| Background | 0.6305 | 0.2750 | 0.7409 | 0.9717 | 0.8612 | 30.83 | 4.80 | 4.38 |
| Mixed CE | 0.6141 | 0.2868 | 0.7341 | 0.9727 | 0.8548 | 35.57 | 3.49 | 3.32 |
| Mixed cost | 0.6151 | 0.2846 | 0.7381 | 0.9727 | 0.8611 | 36.54 | 3.41 | 3.50 |
| Mixed CDF² | 0.6140 | 0.2704 | 0.7312 | 0.9733 | 0.8695 | 13.33 | 3.37 | 3.14 |
| Scaled mixed CE | 0.6288 | 0.2764 | 0.7234 | 0.9734 | 0.8627 | 35.83 | 3.53 | 4.02 |

</details>

<details>
<summary>DINOv3 CLS</summary>

[Training records](../reports/shortcut_mitigation/foundation/dinov3_cls.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.6325 | 0.2771 | 0.7406 | 0.9718 | 0.8557 | 30.00 | 5.24 | 5.75 |
| Width weighting | 0.6363 | 0.2782 | 0.7273 | 0.9708 | 0.8526 | 32.50 | 4.90 | 5.71 |
| Background | 0.6208 | 0.2893 | 0.7297 | 0.9703 | 0.8459 | 32.50 | 3.37 | 3.53 |
| Mixed CE | 0.6219 | 0.2850 | 0.7368 | 0.9712 | 0.8458 | 25.00 | 2.86 | 2.81 |
| Mixed cost | 0.6357 | 0.2796 | 0.7368 | 0.9713 | 0.8527 | 32.50 | 2.82 | 3.00 |
| Mixed CDF² | 0.6206 | 0.2889 | 0.7344 | 0.9713 | 0.8479 | 25.00 | 2.88 | 2.78 |
| Scaled mixed CE | 0.6204 | 0.2825 | 0.7177 | 0.9710 | 0.8532 | 15.00 | 3.25 | 3.56 |

</details>

<details>
<summary>DINOv3 patch mean</summary>

[Training records](../reports/shortcut_mitigation/foundation/dinov3_patch.json)

| Configuration | Macro F1 ↑ | MAE ↓ | AP3 ↑ | AUROC2 ↑ | QWK ↑ | Worst recall (%) ↑ | Drift2 ↓ | Drift3 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original CE | 0.6012 | 0.2950 | 0.7109 | 0.9699 | 0.8426 | 22.50 | 6.50 | 6.27 |
| Width weighting | 0.6145 | 0.2925 | 0.6921 | 0.9684 | 0.8395 | 31.23 | 5.06 | 5.94 |
| Background | 0.5770 | 0.3064 | 0.6870 | 0.9688 | 0.8397 | 23.33 | 3.64 | 4.99 |
| Mixed CE | 0.5713 | 0.3079 | 0.6900 | 0.9689 | 0.8316 | 12.50 | 3.08 | 2.90 |
| Mixed cost | 0.5898 | 0.3032 | 0.6902 | 0.9687 | 0.8429 | 25.83 | 3.05 | 3.15 |
| Mixed CDF² | 0.5699 | 0.3093 | 0.7132 | 0.9692 | 0.8411 | 8.33 | 3.02 | 2.97 |
| Scaled mixed CE | 0.5879 | 0.3121 | 0.7183 | 0.9695 | 0.8323 | 30.00 | 3.39 | 3.51 |

</details>

## Reproduce

Run the [previous training sequence](../README.md#2-reproduce-the-validation-study) through the ordinal comparison, then run the following commands from the repository root.

```bash
python -m pip install -r requirements-foundation.txt
python -m modules.diabetic_retinopathy.training.foundation_features --download
python -m modules.diabetic_retinopathy.training.train_foundation
python -m modules.diabetic_retinopathy.evaluation.time_foundation
python -m modules.diabetic_retinopathy.evaluation.compare_foundation
python -m modules.diabetic_retinopathy.evaluation.plot_foundation
python -m pytest -q
```

The plot needs only the committed comparison JSON. For full reproduction the feature builder downloads three pinned safetensors files and verifies their SHA-256 digests. It reuses completed views in `data/processed/diabetic_retinopathy/mitigation/foundation/`. Model weights, features and fitted heads remain local. All 250 prior per-seed evaluations must match before the comparison accepts new results.

**Limits.** The four encoders differ in architecture, feature dimensions and pretraining. The study cannot isolate those factors or rule out pretraining exposure to these images. RETFound was excluded because approved access to the official checkpoint was unavailable. Validation was reused for method selection. The intervals condition on fitted heads and omit patient clustering, refitting and multiple comparisons. Independent validation remains open.
