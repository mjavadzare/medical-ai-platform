# Does conditioning on grade suppress field-width information?

**Keep the linear mixed + consistency model for follow-up.** Conditioning reduced mean probability drift in all eight comparisons with the corresponding pooled adversary. Five of eight passed the [matched criteria](conditional-protocol.md). None met the replacement criteria against both the zero-strength projection control and the earlier linear selection.

We trained 40 new heads and replayed 100 earlier checkpoints. Each of the 28 methods used five matched seeds, 2,229 Grouped v2 training images and 560 validation images. The ImageNet ResNet50 stayed frozen. All 697 test images remain reserved. Serving weights and calibration are unchanged.

![Changes in width recovery, drift and macro F1 against matched pooled adversaries](../reports/shortcut_mitigation/conditional/comparison.png)

## What improved

The strongest conditional result by both clean macro F1 and mean stability used mixed augmentation, consistency regularization, five adversary updates and a maximum reversal strength of 0.20. The pooled comparator used the same training recipe and a single width classifier. The conditional version started with five identical copies of that classifier. The source grade selected one copy for the auxiliary training objective only. The grading path takes image features alone.

| Measure | Pooled | Conditional | Conditional minus pooled, paired 95% interval |
| --- | ---: | ---: | ---: |
| Macro F1 | 0.5836 | 0.5853 | +0.0017 [−0.0155, +0.0174] |
| AUROC for grades 2–4 | 0.9620 | 0.9680 | +0.0060 [+0.0027, +0.0097] |
| Mean drift | 5.45 pp | 4.99 pp | −0.46 pp [−0.71, −0.25] |
| Within-grade width recovery from hidden features | 84.19% | 82.80% | −1.39 pp [−5.20, +2.32] |
| Within-grade width recovery from grade logits | 61.17% | 57.92% | −3.26 pp [−7.94, +1.42] |

The strongest evidence in this pair concerns drift and binary ranking. Both width recovery intervals include zero. Against the zero-strength projection control, hidden recovery was higher (82.80% versus 80.06%) and scale drift was slightly higher (5.93 versus 5.90 pp). Against the previous linear selection, mean drift was 0.52 pp higher (95% interval −0.04 to +1.04 pp). Clean macro F1 fell by 0.0139, outside the 0.01 screening tolerance. Top-label calibration error rose from 0.0320 to 0.1119.

## Width recovery inside each grade

A fresh standardized, balanced ridge classifier learned to distinguish the two most common training width bins within each grade. We measured balanced accuracy in the same two validation bins. The score averages the five grades equally. Chance is 50%. A classifier that only knows grade cannot distinguish two widths within that grade.

| Grade | Training counts by width | Validation counts by width | Bins used for the probe | Validation images |
| ---: | ---: | ---: | --- | ---: |
| 0 | 315 / 2 / 832 | 68 / 1 / 218 | Narrow and wide | 286 |
| 1 | 3 / 31 / 180 | 2 / 10 / 44 | Middle and wide | 54 |
| 2 | 1 / 248 / 340 | 0 / 53 / 95 | Middle and wide | 148 |
| 3 | 13 / 20 / 74 | 2 / 6 / 19 | Middle and wide | 25 |
| 4 | 2 / 64 / 104 | 1 / 17 / 24 | Middle and wide | 41 |

Counts run from narrow (<170 px) through middle (170–189 px) to wide (≥190 px). The within-grade probe uses 554 validation images. All training images contributed to fitting the grade and width heads. The six omitted validation records still contribute to the full grading analysis.

The following table shows hidden width recovery in percent for the mixed recipe with the zero-strength control and the two five-step models at strength 0.20.

| Model | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero control | 99.44 | 78.05 | 91.49 | 60.00 | 71.32 |
| Pooled | 99.82 | 81.09 | 92.09 | 62.72 | 85.22 |
| Conditional | 99.72 | 78.18 | 92.96 | 70.53 | 72.62 |

Width remained nearly perfectly recoverable in grade 0. Changes elsewhere varied by grade. Grade 3 has only six middle-width examples in validation. Its estimate is especially sensitive to individual cases. The grade-0 comparison also spans wider-separated bins. Recoverability alone does not establish causal reliance on field width.

## Results for all 28 methods

AUROC ranks grades 2–4 against 0–1. ECE is top-label calibration error. Gray 96 is the mean absolute change in the probability of grade ≥2 after changing only eligible exterior pixels on 530 images. Scale measures the same quantity after shrinking all 560 images to 196 px on a black 224 px canvas, which can reduce detail. Drift averages these two measures. All three columns use percentage points (pp). Lower drift indicates greater stability.

Hidden and Output give within-grade width recovery percentages from the 64-dimensional projection and centered grade logits, respectively. Linear heads have no such projection. Conditional rows are paired with the pooled method of the same recipe, update schedule and strength. Zero blocks the adversarial gradient. Each method links to its per-seed training report.

### Linear heads

| Method | Macro F1 | AUROC | ECE | Gray 96 | Scale | Drift | Hidden | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../reports/shortcut_mitigation/baseline.json) | 0.5982 | 0.9727 | 0.0262 | 6.92 | 8.05 | 7.49 | — | 64.79 |
| [Width weighting](../reports/shortcut_mitigation/width.json) | 0.6127 | 0.9723 | 0.0348 | 7.07 | 7.25 | 7.16 | — | 63.88 |
| [Background](../reports/shortcut_mitigation/background.json) | 0.6149 | 0.9714 | 0.0384 | 3.99 | 8.02 | 6.01 | — | 65.28 |
| [Scale](../reports/shortcut_mitigation/scale.json) | 0.6011 | 0.9721 | 0.0236 | 9.39 | 5.91 | 7.65 | — | 66.83 |
| [Mixed](../reports/shortcut_mitigation/mixed.json) | 0.6117 | 0.9718 | 0.0339 | 4.25 | 6.21 | 5.23 | — | 68.10 |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.5993 | 0.9713 | 0.0320 | 3.27 | 5.66 | 4.47 | — | 67.11 |

### Original images with a trainable projection

| Method | Macro F1 | AUROC | ECE | Gray 96 | Scale | Drift | Hidden | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original, zero](../reports/shortcut_mitigation/grl/plain_control.json) | 0.5614 | 0.9624 | 0.1793 | 10.64 | 10.90 | 10.77 | 74.43 | 59.35 |
| [Original, 0.05, simultaneous](../reports/shortcut_mitigation/grl/plain_grl05.json) | 0.5554 | 0.9547 | 0.1779 | 11.40 | 12.39 | 11.90 | 76.08 | 58.70 |
| [Conditional, 0.05, simultaneous](../reports/shortcut_mitigation/conditional/cond_plain_grl05.json) | 0.5516 | 0.9598 | 0.1775 | 11.54 | 10.81 | 11.18 | 77.05 | 58.49 |
| [Original, 0.05, 1 step](../reports/shortcut_mitigation/multistep/alt1_plain_grl05.json) | 0.5546 | 0.9546 | 0.1805 | 11.51 | 12.24 | 11.87 | 77.83 | 57.91 |
| [Original, 0.05, 5 steps](../reports/shortcut_mitigation/multistep/alt5_plain_grl05.json) | 0.5605 | 0.9562 | 0.1781 | 11.22 | 11.59 | 11.40 | 75.90 | 56.53 |
| [Conditional, 0.05, 5 steps](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl05.json) | 0.5435 | 0.9613 | 0.1803 | 10.83 | 10.31 | 10.57 | 77.07 | 55.98 |
| [Original, 0.20, simultaneous](../reports/shortcut_mitigation/grl/plain_grl20.json) | 0.5574 | 0.9421 | 0.1690 | 11.23 | 12.77 | 12.00 | 85.57 | 68.64 |
| [Conditional, 0.20, simultaneous](../reports/shortcut_mitigation/conditional/cond_plain_grl20.json) | 0.5465 | 0.9627 | 0.1706 | 11.47 | 10.05 | 10.76 | 82.84 | 57.89 |
| [Original, 0.20, 1 step](../reports/shortcut_mitigation/multistep/alt1_plain_grl20.json) | 0.5561 | 0.9390 | 0.1732 | 11.66 | 12.68 | 12.17 | 84.23 | 70.28 |
| [Original, 0.20, 5 steps](../reports/shortcut_mitigation/multistep/alt5_plain_grl20.json) | 0.5556 | 0.9494 | 0.1660 | 11.07 | 11.21 | 11.14 | 81.41 | 65.76 |
| [Conditional, 0.20, 5 steps](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl20.json) | 0.5498 | 0.9640 | 0.1627 | 10.95 | 9.45 | 10.20 | 81.09 | 55.28 |

### Mixed augmentation and consistency with a trainable projection

| Method | Macro F1 | AUROC | ECE | Gray 96 | Scale | Drift | Hidden | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mixed, zero](../reports/shortcut_mitigation/grl/paired_control.json) | 0.5753 | 0.9668 | 0.1215 | 4.42 | 5.90 | 5.16 | 80.06 | 65.59 |
| [Mixed, 0.05, simultaneous](../reports/shortcut_mitigation/grl/paired_grl05.json) | 0.5778 | 0.9652 | 0.1193 | 4.44 | 6.13 | 5.29 | 83.65 | 58.98 |
| [Conditional, 0.05, simultaneous](../reports/shortcut_mitigation/conditional/cond_paired_grl05.json) | 0.5702 | 0.9653 | 0.1221 | 4.32 | 5.99 | 5.15 | 79.60 | 60.92 |
| [Mixed, 0.05, 1 step](../reports/shortcut_mitigation/multistep/alt1_paired_grl05.json) | 0.5694 | 0.9651 | 0.1212 | 4.40 | 6.12 | 5.26 | 82.91 | 58.43 |
| [Mixed, 0.05, 5 steps](../reports/shortcut_mitigation/multistep/alt5_paired_grl05.json) | 0.5703 | 0.9653 | 0.1207 | 4.43 | 6.07 | 5.25 | 79.93 | 60.63 |
| [Conditional, 0.05, 5 steps](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl05.json) | 0.5661 | 0.9658 | 0.1211 | 4.40 | 6.00 | 5.20 | 79.07 | 60.32 |
| [Mixed, 0.20, simultaneous](../reports/shortcut_mitigation/grl/paired_grl20.json) | 0.5758 | 0.9621 | 0.1050 | 4.67 | 6.57 | 5.62 | 85.76 | 67.89 |
| [Conditional, 0.20, simultaneous](../reports/shortcut_mitigation/conditional/cond_paired_grl20.json) | 0.5750 | 0.9669 | 0.1193 | 4.16 | 6.01 | 5.08 | 83.37 | 59.02 |
| [Mixed, 0.20, 1 step](../reports/shortcut_mitigation/multistep/alt1_paired_grl20.json) | 0.5774 | 0.9610 | 0.1064 | 4.70 | 6.65 | 5.68 | 86.35 | 66.11 |
| [Mixed, 0.20, 5 steps](../reports/shortcut_mitigation/multistep/alt5_paired_grl20.json) | 0.5836 | 0.9620 | 0.1017 | 4.40 | 6.50 | 5.45 | 84.19 | 61.17 |
| [Conditional, 0.20, 5 steps](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl20.json) | 0.5853 | 0.9680 | 0.1119 | 4.05 | 5.93 | 4.99 | 82.80 | 57.92 |

## Interpretation and reproduction

The [aggregate report](../reports/shortcut_mitigation/conditional/comparison.json) contains grade-specific scores, paired comparisons, outline controls and flips. The conditional training adversary receives the true grade for its auxiliary diagnostic. Direct comparisons use independent probes, since the pooled adversary lacks that information. Conditional routing adds auxiliary parameters. This experiment cannot isolate the effect of increased auxiliary capacity.

The 1,000 paired bootstrap draws preserve grade and width cells for within-grade diagnostics and grade counts for grading and stress tests. Intervals condition on fitted models and probes. They omit refitting, patient clustering, repeated validation and multiple comparisons. The results are exploratory.

Use the training environment and local artifacts from the [previous experiments](multistep-adversary.md#reproduce). The new checkpoints use separate names under `data/processed/diabetic_retinopathy/mitigation/` outside Git. The plot reads only the tracked comparison file.

```bash
python -m modules.diabetic_retinopathy.training.train_grl --conditional
python -m modules.diabetic_retinopathy.evaluation.compare_conditional
python -m modules.diabetic_retinopathy.evaluation.plot_conditional
python -m pytest -q
```

For a single training configuration use `--arms cond_alt5_paired_grl20` in place of `--conditional`. Replaying the full comparison requires all 140 checkpoints.
