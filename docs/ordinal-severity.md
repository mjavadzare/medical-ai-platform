# Does ordinal training improve grading and detection of grades 3–4?

**Keep mixed augmentation + consistency with cross-entropy (CE) as the research reference.** Cost-sensitive training came closest to meeting the [prespecified criteria](ordinal-protocol.md). It lowered mean absolute grade error (MAE) from 0.2857 to 0.2811, but the paired 95% interval for the change crossed zero (−0.0132 to +0.0032). Its grade ≥3 probability drift increased by 0.21 percentage points (pp), with an interval of +0.15 to +0.27 pp.

We trained 80 new heads and replayed 170 earlier ones on the same frozen ImageNet ResNet50 features. Each of the 50 methods used five matched seeds. Grouped v2 contributed 2,229 training and 560 validation images. Only 69 validation images had grades 3 or 4. All 697 test images remain reserved. Serving weights and calibration are unchanged.

![Changes from matched cross-entropy controls in grade error, severity ranking and severity drift](../reports/shortcut_mitigation/ordinal/comparison.png)

## What changed

- **Ranking grades 3–4.** Paired CDF² achieved the highest average precision (AP3) among all 50 methods, 0.7089 versus 0.6960 for the reference. The change was +0.0130 (paired 95% interval −0.0064 to +0.0362). All 16 AP3 intervals against matched CE included zero. CDF² also increased MAE to 0.2961 and reduced worst-group recall from 25.00% to 15.79%.
- **Stability.** Paired CORN gave the lowest observed drift at both severity boundaries. Grade ≥3 drift fell by 0.47 pp (−0.63 to −0.32 pp), but macro F1 fell by 0.0228 (−0.0483 to −0.0004). Paired CORAL never predicted grade 3 in any of the five runs. On average it assigned the 27 grade-3 images to grade 2 in 12 cases and to grade 4 in 15. Its grade ≥3 AUROC of 0.9242 masks this failure.
- **Auxiliary tasks.** The joint loss uses the same five grade logits for four ordinal targets and extra supervision at the grade ≥3 boundary. Compared with paired CE + severity alone, joint training changed AP3 by +0.0006 (−0.0018 to +0.0032) and increased grade ≥3 drift by 0.07 pp. Against paired CE + ordinal alone, the AP3 change was +0.0026 (−0.0063 to +0.0121). We found no clear advantage to combining the tasks.
- **Earlier methods.** Width weighting still gave the lowest observed MAE (0.2725). Background augmentation led on macro F1 (0.6149), while fixed equal group weights on originals led on worst-group recall (36.84%). These rankings are descriptive.

## How much does the threshold matter?

The default five-way decision uses the highest-probability grade. For the separate binary analysis, we summed probabilities for grades 3 and 4. In each of five grade-stratified validation folds we applied a cutoff estimated on the other four folds' negatives, targeting at least 95% specificity there. The table reports actual held-fold performance pooled per seed, then averaged across seeds. All values are percentages.

| Training method | Argmax sensitivity | Argmax specificity | Cross-fitted sensitivity | Cross-fitted specificity |
| --- | ---: | ---: | ---: | ---: |
| Linear CE | 46.67 | 97.15 | 55.65 | 95.03 |
| Mixed + consistency | 43.77 | 97.68 | 62.90 | 95.11 |
| Paired equal weights | 57.97 | 94.79 | 63.48 | 94.95 |
| Paired Cost-sensitive | 48.12 | 97.31 | 64.64 | 95.11 |
| Paired CDF² | 46.96 | 97.68 | 65.22 | 95.03 |
| Paired CORN | 39.13 | 97.76 | 62.32 | 95.11 |
| Paired Joint | 46.09 | 97.80 | 62.03 | 95.07 |

The reference gained 19.13 pp in sensitivity while giving up 2.57 pp in specificity. At the cross-fitted operating point, paired CDF² exceeded the reference by 2.32 pp in sensitivity at slightly lower specificity. A binary cutoff does not correct the five-way grade. Under argmax, paired CDF² assigned a mean of 5.8 of the 69 grade-3/4 images to grades 0–1, versus 4.2 for the reference. The cutoff exercise reuses validation data and does not define an operating threshold for deployment.

## Results on identical validation images

MAE uses the absolute difference between the source grade and argmax grade. QWK is quadratic weighted kappa. AP3 and AUROC3 use grades 3–4 versus 0–2. AUROC2 uses grades 2–4 versus 0–1. Drift2 and Drift3 are mean absolute probability changes (pp) at those boundaries, averaged over gray exterior fill on 530 images and scaling on all 560. Worst recall is the mean per-seed minimum exact-grade recall over [ten grade and width groups](groupdro.md). Paired training uses mixed augmentation plus consistency. Each method links to its training record.

### Original images

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Linear CE](../reports/shortcut_mitigation/baseline.json) | 0.2886 | 0.6923 | 0.5982 | 0.8470 | 0.9727 | 0.9278 | 7.49 | 8.52 | 22.63 |
| [Focal](../reports/shortcut_mitigation/ordinal/ord_plain_focal.json) | 0.2954 | 0.6908 | 0.5796 | 0.8420 | 0.9732 | 0.9272 | 7.91 | 8.06 | 15.79 |
| [CORAL](../reports/shortcut_mitigation/ordinal/ord_plain_coral.json) | 0.3371 | 0.6506 | 0.5072 | 0.8420 | 0.9660 | 0.9226 | 7.82 | 5.92 | 8.42 |
| [CORN](../reports/shortcut_mitigation/ordinal/ord_plain_corn.json) | 0.2964 | 0.6853 | 0.5738 | 0.8457 | 0.9737 | 0.9287 | 7.63 | 7.31 | 21.05 |
| [CDF²](../reports/shortcut_mitigation/ordinal/ord_plain_cdf2.json) | 0.2868 | 0.7021 | 0.5996 | 0.8466 | 0.9718 | 0.9303 | 7.69 | 8.97 | 15.79 |
| [Cost-sensitive](../reports/shortcut_mitigation/ordinal/ord_plain_cost.json) | 0.2911 | 0.6960 | 0.6080 | 0.8479 | 0.9729 | 0.9287 | 7.40 | 9.09 | 26.32 |
| [CE + ordinal](../reports/shortcut_mitigation/ordinal/ord_plain_ordinal.json) | 0.2900 | 0.6929 | 0.5897 | 0.8469 | 0.9726 | 0.9278 | 7.50 | 8.67 | 18.95 |
| [CE + severity](../reports/shortcut_mitigation/ordinal/ord_plain_severity.json) | 0.2896 | 0.6960 | 0.5887 | 0.8457 | 0.9720 | 0.9287 | 7.46 | 8.45 | 17.63 |
| [Joint](../reports/shortcut_mitigation/ordinal/ord_plain_joint.json) | 0.2879 | 0.6948 | 0.5888 | 0.8470 | 0.9721 | 0.9283 | 7.50 | 8.58 | 16.84 |

### Paired images

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.2857 | 0.6960 | 0.5993 | 0.8441 | 0.9713 | 0.9309 | 4.47 | 3.64 | 25.00 |
| [Focal](../reports/shortcut_mitigation/ordinal/ord_paired_focal.json) | 0.2886 | 0.6987 | 0.5934 | 0.8451 | 0.9722 | 0.9312 | 4.75 | 3.77 | 23.95 |
| [CORAL](../reports/shortcut_mitigation/ordinal/ord_paired_coral.json) | 0.3554 | 0.6451 | 0.4489 | 0.8311 | 0.9630 | 0.9242 | 4.22 | 3.55 | 0.00 |
| [CORN](../reports/shortcut_mitigation/ordinal/ord_paired_corn.json) | 0.2961 | 0.6867 | 0.5765 | 0.8360 | 0.9720 | 0.9305 | 4.15 | 3.16 | 15.79 |
| [CDF²](../reports/shortcut_mitigation/ordinal/ord_paired_cdf2.json) | 0.2961 | 0.7089 | 0.6015 | 0.8385 | 0.9721 | 0.9338 | 4.35 | 3.82 | 15.79 |
| [Cost-sensitive](../reports/shortcut_mitigation/ordinal/ord_paired_cost.json) | 0.2811 | 0.6999 | 0.6085 | 0.8497 | 0.9715 | 0.9314 | 4.42 | 3.85 | 31.10 |
| [CE + ordinal](../reports/shortcut_mitigation/ordinal/ord_paired_ordinal.json) | 0.2846 | 0.6992 | 0.5982 | 0.8464 | 0.9715 | 0.9312 | 4.53 | 3.76 | 24.21 |
| [CE + severity](../reports/shortcut_mitigation/ordinal/ord_paired_severity.json) | 0.2875 | 0.7012 | 0.5905 | 0.8463 | 0.9705 | 0.9324 | 4.47 | 3.83 | 23.16 |
| [Joint](../reports/shortcut_mitigation/ordinal/ord_paired_joint.json) | 0.2857 | 0.7018 | 0.5905 | 0.8480 | 0.9708 | 0.9319 | 4.54 | 3.90 | 22.11 |

### Earlier methods

<details>
<summary>Linear, adversarial and GroupDRO results on the same endpoints</summary>

#### Linear heads

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Linear CE](../reports/shortcut_mitigation/baseline.json) | 0.2886 | 0.6923 | 0.5982 | 0.8470 | 0.9727 | 0.9278 | 7.49 | 8.52 | 22.63 |
| [Width weighting](../reports/shortcut_mitigation/width.json) | 0.2725 | 0.6945 | 0.6127 | 0.8544 | 0.9723 | 0.9271 | 7.16 | 7.98 | 26.32 |
| [Background](../reports/shortcut_mitigation/background.json) | 0.2804 | 0.6980 | 0.6149 | 0.8527 | 0.9714 | 0.9288 | 6.01 | 7.36 | 31.58 |
| [Scale](../reports/shortcut_mitigation/scale.json) | 0.2807 | 0.6935 | 0.6011 | 0.8493 | 0.9721 | 0.9280 | 7.65 | 4.61 | 23.16 |
| [Mixed only](../reports/shortcut_mitigation/mixed.json) | 0.2757 | 0.7010 | 0.6117 | 0.8527 | 0.9718 | 0.9303 | 5.23 | 4.26 | 31.10 |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.2857 | 0.6960 | 0.5993 | 0.8441 | 0.9713 | 0.9309 | 4.47 | 3.64 | 25.00 |

#### Gradient reversal and alternating updates

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original / control](../reports/shortcut_mitigation/grl/plain_control.json) | 0.3132 | 0.6322 | 0.5614 | 0.8361 | 0.9624 | 0.9030 | 10.77 | 9.98 | 10.53 |
| [Original / λ 0.05](../reports/shortcut_mitigation/grl/plain_grl05.json) | 0.3264 | 0.6287 | 0.5554 | 0.8281 | 0.9547 | 0.8934 | 11.90 | 8.72 | 10.53 |
| [Original / λ 0.20](../reports/shortcut_mitigation/grl/plain_grl20.json) | 0.3271 | 0.6350 | 0.5574 | 0.8268 | 0.9421 | 0.8965 | 12.00 | 8.48 | 11.58 |
| [Paired / control](../reports/shortcut_mitigation/grl/paired_control.json) | 0.2943 | 0.6823 | 0.5753 | 0.8432 | 0.9668 | 0.9200 | 5.16 | 4.49 | 14.47 |
| [Paired / λ 0.05](../reports/shortcut_mitigation/grl/paired_grl05.json) | 0.2936 | 0.6784 | 0.5778 | 0.8439 | 0.9652 | 0.9203 | 5.29 | 4.64 | 13.42 |
| [Paired / λ 0.20](../reports/shortcut_mitigation/grl/paired_grl20.json) | 0.3089 | 0.6693 | 0.5758 | 0.8337 | 0.9621 | 0.9192 | 5.62 | 4.80 | 15.66 |
| [1-step Original / λ 0.05](../reports/shortcut_mitigation/multistep/alt1_plain_grl05.json) | 0.3250 | 0.6250 | 0.5546 | 0.8291 | 0.9546 | 0.8929 | 11.87 | 8.88 | 10.53 |
| [1-step Original / λ 0.20](../reports/shortcut_mitigation/multistep/alt1_plain_grl20.json) | 0.3311 | 0.6251 | 0.5561 | 0.8221 | 0.9390 | 0.8887 | 12.17 | 8.53 | 10.53 |
| [1-step Paired / λ 0.05](../reports/shortcut_mitigation/multistep/alt1_paired_grl05.json) | 0.2971 | 0.6785 | 0.5694 | 0.8416 | 0.9651 | 0.9201 | 5.26 | 4.63 | 10.00 |
| [1-step Paired / λ 0.20](../reports/shortcut_mitigation/multistep/alt1_paired_grl20.json) | 0.3086 | 0.6693 | 0.5774 | 0.8324 | 0.9610 | 0.9181 | 5.68 | 4.68 | 14.08 |
| [5-step Original / λ 0.05](../reports/shortcut_mitigation/multistep/alt5_plain_grl05.json) | 0.3179 | 0.6360 | 0.5605 | 0.8336 | 0.9562 | 0.8972 | 11.40 | 8.89 | 10.53 |
| [5-step Original / λ 0.20](../reports/shortcut_mitigation/multistep/alt5_plain_grl20.json) | 0.3232 | 0.6345 | 0.5556 | 0.8300 | 0.9494 | 0.9001 | 11.14 | 8.73 | 10.09 |
| [5-step Paired / λ 0.05](../reports/shortcut_mitigation/multistep/alt5_paired_grl05.json) | 0.2993 | 0.6778 | 0.5703 | 0.8399 | 0.9653 | 0.9202 | 5.25 | 4.61 | 7.50 |
| [5-step Paired / λ 0.20](../reports/shortcut_mitigation/multistep/alt5_paired_grl20.json) | 0.2968 | 0.6709 | 0.5836 | 0.8436 | 0.9620 | 0.9141 | 5.45 | 4.61 | 16.58 |

#### Grade-conditioned adversaries

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Conditional Original / λ 0.05](../reports/shortcut_mitigation/conditional/cond_plain_grl05.json) | 0.3200 | 0.6304 | 0.5516 | 0.8320 | 0.9598 | 0.8948 | 11.18 | 9.18 | 8.42 |
| [Conditional Original / λ 0.20](../reports/shortcut_mitigation/conditional/cond_plain_grl20.json) | 0.3079 | 0.6365 | 0.5465 | 0.8413 | 0.9627 | 0.9069 | 10.76 | 8.67 | 2.11 |
| [Conditional Paired / λ 0.05](../reports/shortcut_mitigation/conditional/cond_paired_grl05.json) | 0.2971 | 0.6791 | 0.5702 | 0.8420 | 0.9653 | 0.9207 | 5.15 | 4.64 | 8.16 |
| [Conditional Paired / λ 0.20](../reports/shortcut_mitigation/conditional/cond_paired_grl20.json) | 0.2968 | 0.6761 | 0.5750 | 0.8416 | 0.9669 | 0.9206 | 5.08 | 4.76 | 13.42 |
| [Conditional 5-step Original / λ 0.05](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl05.json) | 0.3261 | 0.6380 | 0.5435 | 0.8275 | 0.9613 | 0.9046 | 10.57 | 9.44 | 6.32 |
| [Conditional 5-step Original / λ 0.20](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl20.json) | 0.3082 | 0.6469 | 0.5498 | 0.8386 | 0.9640 | 0.9119 | 10.20 | 8.53 | 6.32 |
| [Conditional 5-step Paired / λ 0.05](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl05.json) | 0.2979 | 0.6808 | 0.5661 | 0.8421 | 0.9658 | 0.9214 | 5.20 | 4.60 | 7.76 |
| [Conditional 5-step Paired / λ 0.20](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl20.json) | 0.2914 | 0.6786 | 0.5853 | 0.8452 | 0.9680 | 0.9206 | 4.99 | 4.62 | 12.50 |

#### Fixed weights and GroupDRO

| Method | MAE ↓ | AP3 ↑ | Macro F1 | QWK | AUROC2 | AUROC3 | Drift2 | Drift3 | Worst recall (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original / fixed](../reports/shortcut_mitigation/groupdro/dro_plain_fixed.json) | 0.3043 | 0.6910 | 0.6102 | 0.8452 | 0.9712 | 0.9265 | 8.12 | 9.07 | 36.84 |
| [Original / η 0.05](../reports/shortcut_mitigation/groupdro/dro_plain_05.json) | 0.2986 | 0.6908 | 0.6130 | 0.8463 | 0.9696 | 0.9250 | 8.64 | 9.34 | 33.33 |
| [Original / η 0.20](../reports/shortcut_mitigation/groupdro/dro_plain_20.json) | 0.3189 | 0.6924 | 0.5972 | 0.8342 | 0.9654 | 0.9225 | 9.50 | 9.84 | 29.08 |
| [Paired / fixed](../reports/shortcut_mitigation/groupdro/dro_paired_fixed.json) | 0.3068 | 0.6937 | 0.5967 | 0.8482 | 0.9694 | 0.9311 | 5.00 | 4.40 | 33.68 |
| [Paired / η 0.05](../reports/shortcut_mitigation/groupdro/dro_paired_05.json) | 0.3111 | 0.6984 | 0.5970 | 0.8393 | 0.9671 | 0.9297 | 5.29 | 4.49 | 31.58 |
| [Paired / η 0.20](../reports/shortcut_mitigation/groupdro/dro_paired_20.json) | 0.3539 | 0.6978 | 0.5839 | 0.8113 | 0.9606 | 0.9260 | 5.80 | 4.71 | 31.58 |

</details>

## Reproduction and uncertainty

The [comparison JSON](../reports/shortcut_mitigation/ordinal/comparison.json) includes per-seed scores, threshold diagnostics, calibration metrics and paired intervals. Keys `primary` and `drift3` hold drift as fractions at grade ≥2 and ≥3 respectively. Intervals use 1,000 matched resamples stratified by grade and field width, averaging the five fitted heads' metrics in each draw. The smallest group has eight images. These intervals omit refitting, unknown patient clustering, multiple comparisons and prior validation reuse.

Use the [training environment and earlier checkpoint sequence](../README.md#2-reproduce-the-validation-study) through the GroupDRO comparison. The ordinal trainer needs the cached training and validation features. The full comparison needs all 250 local checkpoints, while the plot reads only the committed aggregate JSON.

```bash
python -m modules.diabetic_retinopathy.training.train_ordinal
python -m modules.diabetic_retinopathy.evaluation.compare_ordinal
python -m modules.diabetic_retinopathy.evaluation.plot_ordinal
python -m pytest -q
```

For a single objective, append `--arms ord_plain_cost ord_paired_cost` to the training command. Each saved head is reloaded and checked against the original predictions. Replaying all 34 earlier methods reproduced their published means exactly. As an additional control, rerunning CE at seed 10 with each recipe reproduced every original parameter and all 30 logged loss values.
