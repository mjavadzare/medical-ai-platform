# Does gradient reversal remove information about the field of view?

**Keep the previous linear mixed + consistency head for follow-up.** None of the four gradient reversal (GRL) variants met the [prespecified criteria](grl-protocol.md). In every comparison with the matching zero-strength control, a fresh classifier recovered field width more accurately from hidden features on average. Predictions also became more sensitive to background and scale changes.

The adversary itself gave a different impression. In the mixed recipe at strength 0.20, its balanced accuracy fell from 91.0% to 44.4%, while the independent hidden probe rose from 93.1% to 96.8%. Width was still readily accessible to a newly fitted linear classifier.

![Width recovery by the original adversary and a new probe alongside probability drift](../reports/shortcut_mitigation/grl/comparison.png)

## Controlled experiment

We trained 30 heads and replayed all 30 [previous checkpoints](shortcut-mitigation.md) on identical Grouped v2 embeddings. The six new arms share a trainable 64-unit projection after the frozen ImageNet ResNet50. At zero strength, the width classifier still trains but its gradient stops at the projection. Only compare nonzero strengths with their own zero control to isolate the effect of gradient reversal. Comparing to the earlier linear heads also changes model capacity.

Training used 2,229 primary records and evaluation used 560 validation images. Each table row averages five matched seeds. All 697 test images remain reserved. No checkpoint was deployed.

## Grading and robustness

The first six rows are the previous linear heads. New rows give recipe and maximum reversal strength. The output probe predicts one of three width bins from the centered grade logits and reports balanced accuracy. AUROC ranks grades 2–4 against 0–1. QWK measures ordinal agreement and ECE measures top-label calibration error.

Gray 96 and scale report mean absolute changes in the summed grade 2–4 probability, in percentage points. Gray 96 changes exterior pixels on 530 eligible images. The remaining 30 images serve as unchanged controls. Scaling resizes all 560 images to 196 px on a 224 px canvas and can also affect detail. Drift averages those two columns. Lower drift indicates greater stability.

| Method | Macro F1 | AUROC | QWK | ECE | Gray 96 | Scale | Drift | Output probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../reports/shortcut_mitigation/baseline.json) | 0.5982 | 0.9727 | 0.8470 | 0.0262 | 6.92 | 8.05 | 7.49 | 74.3% |
| [Width weighting](../reports/shortcut_mitigation/width.json) | 0.6127 | 0.9723 | 0.8544 | 0.0348 | 7.07 | 7.25 | 7.16 | 72.2% |
| [Background](../reports/shortcut_mitigation/background.json) | 0.6149 | 0.9714 | 0.8527 | 0.0384 | 3.99 | 8.02 | 6.01 | 73.8% |
| [Scale](../reports/shortcut_mitigation/scale.json) | 0.6011 | 0.9721 | 0.8493 | 0.0236 | 9.39 | 5.91 | 7.65 | 74.1% |
| [Mixed](../reports/shortcut_mitigation/mixed.json) | 0.6117 | 0.9718 | 0.8527 | 0.0339 | 4.25 | 6.21 | 5.23 | 73.6% |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.5993 | 0.9713 | 0.8441 | 0.0320 | 3.27 | 5.66 | 4.47 | 73.7% |
| [Original / 0](../reports/shortcut_mitigation/grl/plain_control.json) | 0.5614 | 0.9624 | 0.8361 | 0.1793 | 10.64 | 10.90 | 10.77 | 67.3% |
| [Original / 0.05](../reports/shortcut_mitigation/grl/plain_grl05.json) | 0.5554 | 0.9547 | 0.8281 | 0.1779 | 11.40 | 12.39 | 11.90 | 62.8% |
| [Original / 0.20](../reports/shortcut_mitigation/grl/plain_grl20.json) | 0.5574 | 0.9421 | 0.8268 | 0.1690 | 11.23 | 12.77 | 12.00 | 59.8% |
| [Mixed + consistency / 0](../reports/shortcut_mitigation/grl/paired_control.json) | 0.5753 | 0.9668 | 0.8432 | 0.1215 | 4.42 | 5.90 | 5.16 | 68.3% |
| [Mixed + consistency / 0.05](../reports/shortcut_mitigation/grl/paired_grl05.json) | 0.5778 | 0.9652 | 0.8439 | 0.1193 | 4.44 | 6.13 | 5.29 | 65.6% |
| [Mixed + consistency / 0.20](../reports/shortcut_mitigation/grl/paired_grl20.json) | 0.5758 | 0.9621 | 0.8337 | 0.1050 | 4.67 | 6.57 | 5.62 | 62.6% |

The strongest GRL result by macro F1 was mixed + consistency at 0.05. Its F1 rose by 0.0025 against the corresponding control (paired 95% interval −0.0108 to +0.0171). The previous linear selection still had higher F1, lower calibration error and smaller drift. The original-only control already had high calibration error before reversal, so the entire difference from the earlier baseline cannot be attributed to GRL.

## Where width remains detectable

Field width uses the largest filled red-channel contour above 25. Training bin counts were 334 below 170 px, 365 at 170–189 px and 1,530 at 190 px or more. To account for imbalance, we average recall across the three bins. A constant width prediction scores one third.

The training adversary and both independent probes are evaluated on unmodified validation images. The probes are balanced ridge classifiers fitted after training, using only the original training representations. The hidden probe sees 64 features. The output probe sees five centered grade logits. Outline AUROC is a separate grading diagnostic on synthetic images with no retinal texture.

| Recipe / strength | Adversary | Hidden probe | Output probe | Outline AUROC |
| --- | ---: | ---: | ---: | ---: |
| Original / 0 | 85.4% | 89.4% | 67.3% | 0.6179 |
| Original / 0.05 | 54.7% | 94.2% | 62.8% | 0.5857 |
| Original / 0.20 | 47.4% | 96.1% | 59.8% | 0.5496 |
| Mixed + consistency / 0 | 91.0% | 93.1% | 68.3% | 0.6126 |
| Mixed + consistency / 0.05 | 59.5% | 94.5% | 65.6% | 0.6014 |
| Mixed + consistency / 0.20 | 44.4% | 96.8% | 62.6% | 0.6719 |

**Changes against each matched zero control** are in percentage points with paired 95% bootstrap intervals. Positive drift means greater sensitivity.

| Recipe / strength | Hidden probe | Output probe | Drift |
| --- | ---: | ---: | ---: |
| Original / 0.05 | +4.81 [+2.97, +6.55] | −4.46 [−6.15, −2.97] | +1.13 [+0.40, +1.81] |
| Original / 0.20 | +6.70 [+5.16, +8.30] | −7.50 [−10.33, −4.71] | +1.23 [+0.14, +2.27] |
| Mixed + consistency / 0.05 | +1.39 [−0.14, +2.81] | −2.75 [−4.08, −1.30] | +0.13 [+0.02, +0.23] |
| Mixed + consistency / 0.20 | +3.67 [+2.57, +4.82] | −5.71 [−7.68, −3.89] | +0.46 [+0.11, +0.85] |

All four output probes became less accurate while the hidden probes remained strong. The difference is relevant when judging a model solely by the training adversary. Width correlates with grade, and decoding it does not establish that the grade classifier used width causally. The 1,000 grade-stratified resamples condition on the fitted models and probes. They do not address repeated use of validation, unknown patient clustering or multiple comparisons.

A useful follow-up would test whether a separately optimized adversary with several updates per projection step closes the gap to the fresh probe. Keep the same zero controls and verify both grading performance and stability before considering a change.

## Reproduction

Use the training environment and the local feature cache and previous linear heads from the [mitigation study](shortcut-mitigation.md#reproduce). If starting fresh, run its feature extraction, training and comparison commands first. The plot can be built from the tracked [aggregate report](../reports/shortcut_mitigation/grl/comparison.json) alone.

```bash
python -m modules.diabetic_retinopathy.training.train_grl
python -m modules.diabetic_retinopathy.evaluation.compare_grl
python -m modules.diabetic_retinopathy.evaluation.plot_grl
python -m pytest -q
```

Checkpoints stay under `data/processed/diabetic_retinopathy/mitigation/` outside Git. The report links above include epoch losses, confusion matrices and width strata. Comparison verifies clean metrics for every saved head and rechecks the earlier sensitivity results before applying the selection rule.
