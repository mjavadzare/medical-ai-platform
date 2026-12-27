# Does adaptive group weighting improve the weakest group?

**Equal group weights gave the highest observed worst-group recall, 36.84%.** The best adaptive GroupDRO model reached 33.33%. All four adaptive configurations had lower worst-group recall and higher sensitivity to framing than their respective fixed controls. The paired recall intervals include zero, so these comparisons do not establish that fixed weighting is superior in general.

Keep the original linear mixed + consistency model as the stability reference. Its mean drift was 4.47 percentage points (pp). For a follow-up focused on underperforming groups, include mixed + consistency with equal group weights. It reached 33.68% worst-group recall versus 25.00% for the stability reference, with drift rising to 5.00 pp.

![Validation recall for ten grade and width groups, plus worst-group recall and probability drift](../reports/shortcut_mitigation/groupdro/comparison.png)

## How to read the results

We trained 30 linear heads and re-evaluated 140 earlier checkpoints using the same frozen ImageNet ResNet50 features. Each method has five matched seeds and uses Grouped v2 with 2,229 primary training images and 560 validation images. The 697 test images remain sealed. Serving weights and calibration are unchanged.

The [protocol](groupdro-protocol.md) defines ten groups by crossing five true grades with source field width below 190 px or at least 190 px. We merged two narrower bins to avoid an empty validation group. The training weights and evaluation strata use grade and width. Inference uses image features alone.

- **Worst recall** averages the five per-seed minimum group recalls. For each group we count predictions of the exact five-class grade. The limiting group can change across seeds, so the minimum of the displayed cell means can differ from this score.
- **Mean recall** weights the ten groups equally. Worst CE averages the maximum group cross-entropy per seed. Lower CE is better. GroupDRO targets training cross-entropy. The primary validation endpoint is recall.
- **QWK** measures ordinal agreement. AUROC ranks grades 2–4 against 0–1. ECE is the ten-bin top-label calibration error.
- **Drift** averages the absolute change in the summed probability of grades 2–4 under two interventions. Gray 96 affects 530 eligible exteriors. Scaling shrinks all 560 images to 196 px on a black 224 px canvas and may alter fine detail. Lower drift indicates more stable scores.

## Fixed versus adaptive weights

Every group starts with 10% of the objective. The fixed control retains those shares. Adaptive runs adjust them after each epoch using training-group cross-entropy. The traces contain the shares used at the start of each epoch and the losses at its end. All 900 sets of weights were independently reconstructed from the traces.

| Method | Worst recall (%) | Mean recall (%) | Worst CE | Macro F1 | QWK | AUROC | ECE | Drift (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original / fixed](../reports/shortcut_mitigation/groupdro/dro_plain_fixed.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_plain_fixed.csv)) | 36.84 | 62.66 | 1.4351 | 0.6102 | 0.8452 | 0.9712 | 0.0314 | 8.12 |
| [Original / η 0.05](../reports/shortcut_mitigation/groupdro/dro_plain_05.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_plain_05.csv)) | 33.33 | 62.57 | 1.5521 | 0.6130 | 0.8463 | 0.9696 | 0.0254 | 8.64 |
| [Original / η 0.20](../reports/shortcut_mitigation/groupdro/dro_plain_20.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_plain_20.csv)) | 29.08 | 61.35 | 1.6866 | 0.5972 | 0.8342 | 0.9654 | 0.0290 | 9.50 |
| [Mixed + consistency / fixed](../reports/shortcut_mitigation/groupdro/dro_paired_fixed.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_paired_fixed.csv)) | 33.68 | 61.61 | 1.3833 | 0.5967 | 0.8482 | 0.9694 | 0.0495 | 5.00 |
| [Mixed + consistency / η 0.05](../reports/shortcut_mitigation/groupdro/dro_paired_05.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_paired_05.csv)) | 31.58 | 60.67 | 1.4219 | 0.5970 | 0.8393 | 0.9671 | 0.0627 | 5.29 |
| [Mixed + consistency / η 0.20](../reports/shortcut_mitigation/groupdro/dro_paired_20.json) ([trace](../reports/shortcut_mitigation/groupdro/dro_paired_20.csv)) | 31.58 | 59.68 | 1.4653 | 0.5839 | 0.8113 | 0.9606 | 0.0778 | 5.80 |

### Matched changes from fixed weighting

Differences below are adaptive minus fixed with paired 95% intervals. A positive drift change means less stability.

| Recipe | η | Worst recall change (pp) | Drift change (pp) |
| --- | ---: | ---: | ---: |
| Original | 0.05 | −3.51 [−6.67, 0.00] | +0.53 [+0.40, +0.65] |
| Original | 0.20 | −7.76 [−13.34, 0.00] | +1.38 [+1.11, +1.67] |
| Mixed + consistency | 0.05 | −2.11 [−10.00, 0.00] | +0.29 [+0.22, +0.35] |
| Mixed + consistency | 0.20 | −2.11 [−11.67, 0.00] | +0.80 [+0.64, +0.96] |

### Where the gains and losses occurred

With fixed weights on originals, each seed correctly graded 7 of the 19 wide-field grade-3 images, the limiting group. Worst-group recall increased by 14.21 pp versus baseline (paired 95% interval 0.00 to 27.63 pp). Recall in the 12 narrower grade-1 images rose from 26.7% to 58.3%, while recall in the 53 narrower grade-2 images fell from 96.2% to 84.9%. The higher worst-group score came with uneven changes across grades.

In the last training epoch, GroupDRO on originals at η = 0.20 assigned the wide grade-2 group 23.53% of the objective on average. Its validation recall rose from 52.6% under fixed weights to 65.5%. Wide grade-3 recall fell from 36.8% to 30.5%. These aggregate patterns do not establish why individual predictions changed.

The mixed fixed control reduced worst-group CE from 1.5734 to 1.3833 versus the prior stability reference. Its 8.68 pp increase in worst-group recall had a paired 95% interval of 0.00 to 18.33 pp. The 0.53 pp increase in drift had an interval of 0.35 to 0.69 pp. Under the preset rule no adaptive arm qualified to replace the reference.

## Earlier methods on the same groups

All earlier clean and stress-test summary metrics used here matched the [preceding comparison](conditional-debiasing.md). The new [aggregate report](../reports/shortcut_mitigation/groupdro/comparison.json) provides the common group counts, per-seed recalls and losses, and paired comparisons. Method links point to the original training reports.

### Linear heads

| Method | Worst recall (%) | Mean recall (%) | Worst CE | Macro F1 | QWK | AUROC | ECE | Drift (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../reports/shortcut_mitigation/baseline.json) | 22.63 | 58.37 | 1.6800 | 0.5982 | 0.8470 | 0.9727 | 0.0262 | 7.49 |
| [Width weighting](../reports/shortcut_mitigation/width.json) | 26.32 | 61.91 | 1.7492 | 0.6127 | 0.8544 | 0.9723 | 0.0348 | 7.16 |
| [Background](../reports/shortcut_mitigation/background.json) | 31.58 | 60.41 | 1.6323 | 0.6149 | 0.8527 | 0.9714 | 0.0384 | 6.01 |
| [Scale](../reports/shortcut_mitigation/scale.json) | 23.16 | 59.90 | 1.6987 | 0.6011 | 0.8493 | 0.9721 | 0.0236 | 7.65 |
| [Mixed](../reports/shortcut_mitigation/mixed.json) | 31.10 | 60.47 | 1.6679 | 0.6117 | 0.8527 | 0.9718 | 0.0339 | 5.23 |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 25.00 | 59.18 | 1.5734 | 0.5993 | 0.8441 | 0.9713 | 0.0320 | 4.47 |

### Projected and adversarial heads

Mixed denotes mixed augmentation plus consistency. Controls block the gradient from the width classifier. The default schedule updates both classifiers simultaneously. Step counts identify alternating updates, and λ denotes maximum gradient reversal strength.

| Method | Worst recall (%) | Mean recall (%) | Worst CE | Macro F1 | QWK | AUROC | ECE | Drift (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [original control](../reports/shortcut_mitigation/grl/plain_control.json) | 10.53 | 55.88 | 4.5674 | 0.5614 | 0.8361 | 0.9624 | 0.1793 | 10.77 |
| [original λ 0.05](../reports/shortcut_mitigation/grl/plain_grl05.json) | 10.53 | 54.38 | 4.5251 | 0.5554 | 0.8281 | 0.9547 | 0.1779 | 11.90 |
| [original λ 0.20](../reports/shortcut_mitigation/grl/plain_grl20.json) | 11.58 | 54.15 | 4.6407 | 0.5574 | 0.8268 | 0.9421 | 0.1690 | 12.00 |
| [mixed control](../reports/shortcut_mitigation/grl/paired_control.json) | 14.47 | 56.08 | 2.6908 | 0.5753 | 0.8432 | 0.9668 | 0.1215 | 5.16 |
| [mixed λ 0.05](../reports/shortcut_mitigation/grl/paired_grl05.json) | 13.42 | 56.26 | 2.7534 | 0.5778 | 0.8439 | 0.9652 | 0.1193 | 5.29 |
| [mixed λ 0.20](../reports/shortcut_mitigation/grl/paired_grl20.json) | 15.66 | 55.95 | 2.5796 | 0.5758 | 0.8337 | 0.9621 | 0.1050 | 5.62 |
| [1 step original λ 0.05](../reports/shortcut_mitigation/multistep/alt1_plain_grl05.json) | 10.53 | 54.25 | 4.6226 | 0.5546 | 0.8291 | 0.9546 | 0.1805 | 11.87 |
| [1 step original λ 0.20](../reports/shortcut_mitigation/multistep/alt1_plain_grl20.json) | 10.53 | 54.52 | 4.7493 | 0.5561 | 0.8221 | 0.9390 | 0.1732 | 12.17 |
| [1 step mixed λ 0.05](../reports/shortcut_mitigation/multistep/alt1_paired_grl05.json) | 10.00 | 55.17 | 2.7504 | 0.5694 | 0.8416 | 0.9651 | 0.1212 | 5.26 |
| [1 step mixed λ 0.20](../reports/shortcut_mitigation/multistep/alt1_paired_grl20.json) | 14.08 | 56.19 | 2.6856 | 0.5774 | 0.8324 | 0.9610 | 0.1064 | 5.68 |
| [5 steps original λ 0.05](../reports/shortcut_mitigation/multistep/alt5_plain_grl05.json) | 10.53 | 55.04 | 4.6206 | 0.5605 | 0.8336 | 0.9562 | 0.1781 | 11.40 |
| [5 steps original λ 0.20](../reports/shortcut_mitigation/multistep/alt5_plain_grl20.json) | 10.09 | 54.40 | 4.3007 | 0.5556 | 0.8300 | 0.9494 | 0.1660 | 11.14 |
| [5 steps mixed λ 0.05](../reports/shortcut_mitigation/multistep/alt5_paired_grl05.json) | 7.50 | 55.42 | 2.8105 | 0.5703 | 0.8399 | 0.9653 | 0.1207 | 5.25 |
| [5 steps mixed λ 0.20](../reports/shortcut_mitigation/multistep/alt5_paired_grl20.json) | 16.58 | 57.18 | 2.5775 | 0.5836 | 0.8436 | 0.9620 | 0.1017 | 5.45 |
| [Conditional original λ 0.05](../reports/shortcut_mitigation/conditional/cond_plain_grl05.json) | 8.42 | 54.28 | 4.5019 | 0.5516 | 0.8320 | 0.9598 | 0.1775 | 11.18 |
| [Conditional original λ 0.20](../reports/shortcut_mitigation/conditional/cond_plain_grl20.json) | 2.11 | 53.24 | 4.5051 | 0.5465 | 0.8413 | 0.9627 | 0.1706 | 10.76 |
| [Conditional mixed λ 0.05](../reports/shortcut_mitigation/conditional/cond_paired_grl05.json) | 8.16 | 55.22 | 2.7248 | 0.5702 | 0.8420 | 0.9653 | 0.1221 | 5.15 |
| [Conditional mixed λ 0.20](../reports/shortcut_mitigation/conditional/cond_paired_grl20.json) | 13.42 | 55.98 | 2.7957 | 0.5750 | 0.8416 | 0.9669 | 0.1193 | 5.08 |
| [Conditional 5 steps original λ 0.05](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl05.json) | 6.32 | 53.47 | 4.3525 | 0.5435 | 0.8275 | 0.9613 | 0.1803 | 10.57 |
| [Conditional 5 steps original λ 0.20](../reports/shortcut_mitigation/conditional/cond_alt5_plain_grl20.json) | 6.32 | 53.61 | 4.3061 | 0.5498 | 0.8386 | 0.9640 | 0.1627 | 10.20 |
| [Conditional 5 steps mixed λ 0.05](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl05.json) | 7.76 | 55.06 | 2.7433 | 0.5661 | 0.8421 | 0.9658 | 0.1211 | 5.20 |
| [Conditional 5 steps mixed λ 0.20](../reports/shortcut_mitigation/conditional/cond_alt5_paired_grl20.json) | 12.50 | 56.83 | 2.9181 | 0.5853 | 0.8452 | 0.9680 | 0.1119 | 4.99 |

## Uncertainty and reproduction

Each of 1,000 paired resamples preserves the size of each grade-by-width group. It recomputes the worst group within each draw and seed, then averages over seeds. Intervals condition on fitted heads and omit refitting uncertainty, unknown patient clustering, multiple comparisons and repeated validation. The smallest group has eight images. A bootstrap cannot represent unseen outcomes in a small group. These results are exploratory.

Use the training environment, feature cache and earlier checkpoints from the [conditional study](conditional-debiasing.md#interpretation-and-reproduction). The comparison requires all 170 local checkpoints. The chart only reads the tracked summary. The six new checkpoint families use the `dro_` prefix under `data/processed/diabetic_retinopathy/mitigation/` outside Git.

```bash
python -m modules.diabetic_retinopathy.training.train_groupdro
python -m modules.diabetic_retinopathy.evaluation.compare_groupdro
python -m modules.diabetic_retinopathy.evaluation.plot_groupdro
python -m pytest -q
```

Use `--arms dro_plain_fixed dro_plain_05` to train only that matched pair.
