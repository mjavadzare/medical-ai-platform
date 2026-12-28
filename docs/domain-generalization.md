# Single-source domain generalization

**Removing framing directions reduced sensitivity to image edits but did not improve the primary transfer result.** On ResNet50 with GroupDRO, the joint projection reduced drift on APTOS from 8.64 to 7.23 percentage points. Five-grade macro F1 on IDRiD fell from 0.4460 to 0.4093. The paired change was −0.0367 (95% interval −0.0737 to −0.0014). All four joint projections reduced drift and lost external macro F1 relative to their matched controls.

[Protocol](domain-generalization-protocol.md) · [103 distinct configurations](../reports/domain_generalization/summary.csv) · [Source scores and operating points](../reports/domain_generalization/source.json) · [External matrices and paired intervals](../reports/domain_generalization/comparison.json)

![Matched internal grading, drift and external grading results](../reports/domain_generalization/comparison.png)

## What the comparisons show

- **The random control scored highest.** Removing 15 random directions from ResNet50 with GroupDRO yielded 0.4484, only 0.0025 above unmodified GroupDRO. The random basis was fixed across five training seeds. This small exploratory difference does not establish a benefit of random projection. No targeted projection surpassed unmodified ResNet50 GroupDRO on IDRiD.
- **DINOv3 responded differently.** Under GroupDRO, removing only the background and scale directions reduced drift by 51.7% (7.39 to 3.57 points). External macro F1 rose from 0.3246 to 0.3373, still below the prior DINOv3 mixed cost-sensitive model at 0.3598. Adding the width directions reduced it to 0.3206.
- **The operating point shifted.** For ResNet50 GroupDRO, the joint projection changed grade ≥3 sensitivity from 68.29% to 41.84% and specificity from 87.55% to 94.42% at individually locked APTOS cutoffs. The sensitivity difference was −26.45 points (95% interval −33.95 to −20.00). Specificities differ, so this comparison does not measure sensitivity at equal specificity. Grade ≥3 AUROC also declined from 0.8862 to 0.8619.
- **The grade errors changed too.** Among 152 IDRiD grade 3–4 images, argmax predictions below grade 3 increased from 68.0 to 94.6 on average. The top-label calibration error rose from 0.0499 to 0.1153. A projection can remove information useful for grading alongside framing cues. This study cannot determine which image attributes caused the changes.

## Matched experiment

The two frozen encoders each use the original weighted cross-entropy baseline (CE) or the original-view GroupDRO training recipe (η = 0.05). Each method uses the same five seeds. Three of the 20 configurations reproduce previous controls, leaving 17 new configurations alongside the earlier 86. No IDRiD features or labels were used for fitting, alignment or calibration.

For each grade, estimate the difference between mean embeddings for fields ≥190 and <190 pixels (width), or the mean paired displacement from originals to each of two edits (views). Remove the span of those vectors or their union (joint) using an orthogonal projection. The observed ranks were 5, 10 and 15. Identity preserves the original inputs. Random removes 15 directions sampled independently of the data. Both inference and validation apply the same training-derived transformation to each image independently.

Drift is the mean absolute change in probability of grade ≥2 under background and scale interventions, in percentage points. Worst recall is the lowest exact-grade recall across ten grade-by-width groups per seed. The smallest validation group has eight images. The first three metrics use 560 APTOS validation images. The remaining metrics use 507 IDRiD images.

| Encoder · training · projection | APTOS F1 | Drift ↓ | Worst recall (%) | IDRiD F1 | MAE ↓ | QWK | AUROC ≥2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · CE · identity | 0.5982 | 7.49 | 22.63 | 0.3968 | 0.7022 | 0.6733 | 0.9277 |
| ResNet50 · GroupDRO · identity | 0.6130 | 8.64 | 33.33 | 0.4460 | 0.6454 | 0.7106 | 0.9211 |
| ResNet50 · CE · width | 0.6115 | 8.02 | 26.89 | 0.3829 | 0.7759 | 0.6336 | 0.9244 |
| ResNet50 · GroupDRO · width | 0.6054 | 8.92 | 31.10 | 0.4259 | 0.6951 | 0.6813 | 0.9221 |
| ResNet50 · CE · views | 0.5719 | 6.06 | 20.96 | 0.3929 | 0.6702 | 0.6704 | 0.9251 |
| ResNet50 · GroupDRO · views | 0.5859 | 6.98 | 26.32 | 0.4003 | 0.6943 | 0.6473 | 0.9106 |
| ResNet50 · CE · joint | 0.5672 | 6.47 | 20.88 | 0.3903 | 0.6761 | 0.6628 | 0.9238 |
| ResNet50 · GroupDRO · joint | 0.5865 | 7.23 | 26.32 | 0.4093 | 0.6888 | 0.6545 | 0.9147 |
| ResNet50 · CE · random | 0.6001 | 7.41 | 21.84 | 0.3934 | 0.7365 | 0.6577 | 0.9247 |
| ResNet50 · GroupDRO · random | 0.6075 | 8.61 | 34.74 | 0.4484 | 0.6572 | 0.7108 | 0.9200 |
| DINOv3 CLS · CE · identity | 0.6325 | 5.24 | 30.00 | 0.3423 | 0.8335 | 0.6485 | 0.9307 |
| DINOv3 CLS · GroupDRO · identity | 0.6294 | 7.39 | 32.50 | 0.3246 | 0.9633 | 0.6166 | 0.9259 |
| DINOv3 CLS · CE · width | 0.6361 | 5.96 | 26.67 | 0.3446 | 0.8055 | 0.6622 | 0.9351 |
| DINOv3 CLS · GroupDRO · width | 0.6126 | 6.55 | 34.17 | 0.3381 | 0.9345 | 0.6063 | 0.9307 |
| DINOv3 CLS · CE · views | 0.6299 | 3.07 | 22.50 | 0.3444 | 0.8276 | 0.6552 | 0.9330 |
| DINOv3 CLS · GroupDRO · views | 0.6253 | 3.57 | 29.17 | 0.3373 | 0.9306 | 0.6301 | 0.9271 |
| DINOv3 CLS · CE · joint | 0.6140 | 3.40 | 15.00 | 0.3317 | 0.8402 | 0.6665 | 0.9340 |
| DINOv3 CLS · GroupDRO · joint | 0.6068 | 3.95 | 29.17 | 0.3206 | 0.9412 | 0.6247 | 0.9291 |
| DINOv3 CLS · CE · random | 0.6394 | 5.27 | 32.50 | 0.3472 | 0.8154 | 0.6531 | 0.9296 |
| DINOv3 CLS · GroupDRO · random | 0.6329 | 7.41 | 35.00 | 0.3174 | 0.9736 | 0.6044 | 0.9253 |

## Paired external differences

Each entry is the candidate minus the reference, with a 95% percentile interval. The second row is the primary comparison. The last two compare against the previous research references. The same 1,000 resamples within grade and IDRiD partition were used across methods and seeds. These intervals condition on the trained heads and the observed stratum counts.

| Candidate | Reference | Macro F1 change | MAE change | AUROC ≥2 change |
| --- | --- | ---: | ---: | ---: |
| ResNet50 · CE · joint | ResNet50 · CE · identity | -0.0066 [-0.0344, 0.0267] | -0.0260 [-0.0793, 0.0261] | -0.0039 [-0.0120, 0.0043] |
| ResNet50 · GroupDRO · joint | ResNet50 · GroupDRO · identity | -0.0367 [-0.0737, -0.0014] | 0.0434 [-0.0063, 0.0974] | -0.0063 [-0.0139, 0.0022] |
| DINOv3 CLS · CE · joint | DINOv3 CLS · CE · identity | -0.0106 [-0.0321, 0.0122] | 0.0067 [-0.0497, 0.0612] | 0.0033 [-0.0034, 0.0106] |
| DINOv3 CLS · GroupDRO · joint | DINOv3 CLS · GroupDRO · identity | -0.0040 [-0.0329, 0.0275] | -0.0221 [-0.0694, 0.0280] | 0.0033 [-0.0048, 0.0116] |
| ResNet50 · GroupDRO · joint | ResNet50 · mixed CE | 0.0083 [-0.0270, 0.0418] | 0.0446 [-0.0024, 0.0970] | -0.0220 [-0.0339, -0.0111] |
| ResNet50 · GroupDRO · joint | DINOv3 CLS · mixed cost | 0.0495 [0.0063, 0.0933] | -0.1105 [-0.1980, -0.0248] | -0.0199 [-0.0411, 0.0004] |

The primary decline persisted across the [duplicate sensitivity analyses](external-validation.md#image-audit-and-sensitivity-analysis). Original partitions include duplicate rows and are shown descriptively.

| Macro F1 | Primary 507 | All 516 | Original train 413 | Original test 103 | Geometric check 505 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · GroupDRO · identity | 0.4460 | 0.4496 | 0.4546 | 0.4266 | 0.4462 |
| ResNet50 · GroupDRO · joint | 0.4093 | 0.4130 | 0.4243 | 0.3657 | 0.4107 |

## Interpretation and limits

This is a single-source experiment with proxies for framing variation. We have no verified site or camera groups for training. We saw the [prior IDRiD benchmark](external-validation.md) before specifying this follow-up. Its findings are exploratory and require confirmation on another cohort. Multiplicity, model refitting and possible patient clustering are outside these intervals. The research reference and serving model remain unchanged. The 697 APTOS test images remain reserved.

## Reproduce

Complete the [foundation benchmark](foundation-benchmark.md#reproduce) and [IDRiD validation](external-validation.md#reproduction) first. From the repository root, use the same environment and frozen feature caches.

```bash
python -m modules.diabetic_retinopathy.training.train_domain_generalization
python -m modules.diabetic_retinopathy.evaluation.compare_domain_generalization
python -m modules.diabetic_retinopathy.evaluation.plot_domain_generalization
python -m pytest -q
```

The training command uses 2,229 APTOS training images to estimate the projections and train each head, then checks three historical controls and writes validation scores and cutoffs. The external command verifies each saved basis against training data and recomputes the cutoffs before scoring. It checks the cohort fingerprint, geometric audit and five historical replays. The plot command regenerates the chart and CSV from versioned reports alone.

The CSV lists each method once. For the three repeated controls, `method` keeps the historical name and `dg_arm` identifies the matching experiment. Drift, sensitivity and specificity are fractions. AUROC without a suffix uses grades ≥2. The suffix 3 refers to grades ≥3. The primary IDRiD columns use 507 images. Source train and test in the CSV refer to IDRiD's original partitions, both external to APTOS training.
