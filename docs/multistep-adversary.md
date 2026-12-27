# Does training the width adversary longer help?

**Retain the previous linear mixed + consistency model for follow-up.** Five adversary updates reduced mean drift relative to one update in all four settings. The most stable five-step model still had 5.25 percentage points (pp) of drift, compared with 4.47 pp for the previous selection. The paired difference was +0.78 pp (95% interval +0.18 to +1.39).

We trained 40 heads and replayed 60 earlier checkpoints on the same frozen ImageNet ResNet50 features. All 20 methods used five seeds, 2,229 Grouped v2 training images and 560 validation images. The 697 test images remain reserved. Serving weights and calibration are unchanged.

![Effect of five adversary steps on width recovery, the gap and probability drift](../reports/shortcut_mitigation/multistep/comparison.png)

## What changed

In [simultaneous gradient reversal](gradient-reversal.md), the two classifiers and the projection update together. Here the width classifier first takes one or five steps on a fixed, detached minibatch of original features. The grade classifier and projection then update once using the new width weights. Each run has 1,050 grading updates. Five-step training costs 5,250 width updates, with no additional images. The [protocol](multistep-protocol.md) fixes the comparisons and decision rules before training.

The one-step comparison isolates update order relative to simultaneous training. Comparing five steps with one isolates the effect of repetition within a minibatch. At zero reversal strength, grading receives no adversarial gradient. A unit test checks that both alternating schedules preserve the zero-strength grading weights on a synthetic run.

## Five steps minus one step

Values are mean changes in percentage points with paired 95% bootstrap intervals. Negative values indicate a decrease. The independent probe and the training adversary predict the same three width bins from 64 hidden features. The gap is the absolute difference in their balanced accuracies, computed separately for each seed. A smaller gap can reflect a better adversary even if the width signal remains strong.

| Recipe, maximum strength | Hidden probe | Probe–adversary gap | Drift |
| --- | ---: | ---: | ---: |
| Original, 0.05 | −2.93 [−4.43, −1.47] | −8.09 [−10.19, −6.14] | −0.47 [−0.73, −0.19] |
| Original, 0.20 | −1.55 [−2.63, −0.60] | −0.07 [−1.82, +1.88] | −1.03 [−1.56, −0.54] |
| Mixed + consistency, 0.05 | −1.53 [−2.75, −0.27] | −3.19 [−5.20, −1.22] | −0.01 [−0.08, +0.05] |
| Mixed + consistency, 0.20 | −0.85 [−1.80, +0.16] | +4.79 [+2.54, +7.28] | −0.22 [−0.43, −0.05] |

- **Originals, 0.05** had the clearest narrowing of the gap. Width recovery still reached 91.02% versus 89.43% for the zero control.
- **Mixed + consistency, 0.05** had the lowest five-step drift. Background drift rose slightly from 4.40 to 4.43 pp, so the small average reduction missed the two-intervention rule.
- **Mixed + consistency, 0.20** had the highest five-step macro F1. Its gap widened because the adversary's accuracy fell by more than the independent probe's. The change in F1 against one step was +0.0062 (95% interval −0.0084 to +0.0223).

Three of four five-step arms passed the criteria against one step. All four passed against simultaneous GRL of matching strength. None passed against its own zero control. In particular, all four showed greater mean drift than their zero controls. The independent probes still recovered width at 91–96% balanced accuracy. Width is associated with grade, so decoding it alone cannot establish a causal shortcut.

## Validation results for all 20 methods

AUROC ranks grade 2–4 images against 0–1. ECE is the 10-bin top-label calibration error. Gray 96 and Scale give the mean absolute change in the summed probability of grades 2–4 in pp. Drift averages those two columns. The background fill affects 530 eligible images and leaves 30 controls unchanged. The scale test reduces all 560 images to 196 px on a 224 px black canvas and can change visible detail.

Adversary and Probe are balanced accuracy percentages and Gap is in pp. Zero denotes the projected architecture with no reversal gradient. The six [earlier linear heads](shortcut-mitigation.md) have no 64-dimensional projection or width adversary. Each linked training report contains clean metrics, width strata and confusion matrices. The [aggregate comparison](../reports/shortcut_mitigation/multistep/comparison.json) includes changes in grade and flag predictions, outline-only AUROC, centered-output width probes and paired intervals.

### Projected heads

| Method | Macro F1 | AUROC | ECE | Gray 96 | Scale | Drift | Adversary | Probe | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original, zero](../reports/shortcut_mitigation/grl/plain_control.json) | 0.5614 | 0.9624 | 0.1793 | 10.64 | 10.90 | 10.77 | 85.45 | 89.43 | 3.98 |
| [Original, 0.05, simultaneous](../reports/shortcut_mitigation/grl/plain_grl05.json) | 0.5554 | 0.9547 | 0.1779 | 11.40 | 12.39 | 11.90 | 54.67 | 94.24 | 39.56 |
| [Original, 0.05, 1 step](../reports/shortcut_mitigation/multistep/alt1_plain_grl05.json) | 0.5546 | 0.9546 | 0.1805 | 11.51 | 12.24 | 11.87 | 55.79 | 93.95 | 38.17 |
| [Original, 0.05, 5 steps](../reports/shortcut_mitigation/multistep/alt5_plain_grl05.json) | 0.5605 | 0.9562 | 0.1781 | 11.22 | 11.59 | 11.40 | 60.95 | 91.02 | 30.08 |
| [Original, 0.20, simultaneous](../reports/shortcut_mitigation/grl/plain_grl20.json) | 0.5574 | 0.9421 | 0.1690 | 11.23 | 12.77 | 12.00 | 47.36 | 96.13 | 48.77 |
| [Original, 0.20, 1 step](../reports/shortcut_mitigation/multistep/alt1_plain_grl20.json) | 0.5561 | 0.9390 | 0.1732 | 11.66 | 12.68 | 12.17 | 52.43 | 96.47 | 44.04 |
| [Original, 0.20, 5 steps](../reports/shortcut_mitigation/multistep/alt5_plain_grl20.json) | 0.5556 | 0.9494 | 0.1660 | 11.07 | 11.21 | 11.14 | 50.95 | 94.92 | 43.96 |
| [Mixed + consistency, zero](../reports/shortcut_mitigation/grl/paired_control.json) | 0.5753 | 0.9668 | 0.1215 | 4.42 | 5.90 | 5.16 | 90.98 | 93.12 | 2.13 |
| [Mixed + consistency, 0.05, simultaneous](../reports/shortcut_mitigation/grl/paired_grl05.json) | 0.5778 | 0.9652 | 0.1193 | 4.44 | 6.13 | 5.29 | 59.45 | 94.51 | 35.05 |
| [Mixed + consistency, 0.05, 1 step](../reports/shortcut_mitigation/multistep/alt1_paired_grl05.json) | 0.5694 | 0.9651 | 0.1212 | 4.40 | 6.12 | 5.26 | 61.33 | 94.27 | 32.94 |
| [Mixed + consistency, 0.05, 5 steps](../reports/shortcut_mitigation/multistep/alt5_paired_grl05.json) | 0.5703 | 0.9653 | 0.1207 | 4.43 | 6.07 | 5.25 | 62.99 | 92.74 | 29.75 |
| [Mixed + consistency, 0.20, simultaneous](../reports/shortcut_mitigation/grl/paired_grl20.json) | 0.5758 | 0.9621 | 0.1050 | 4.67 | 6.57 | 5.62 | 44.38 | 96.78 | 52.40 |
| [Mixed + consistency, 0.20, 1 step](../reports/shortcut_mitigation/multistep/alt1_paired_grl20.json) | 0.5774 | 0.9610 | 0.1064 | 4.70 | 6.65 | 5.68 | 52.95 | 96.49 | 43.54 |
| [Mixed + consistency, 0.20, 5 steps](../reports/shortcut_mitigation/multistep/alt5_paired_grl20.json) | 0.5836 | 0.9620 | 0.1017 | 4.40 | 6.50 | 5.45 | 47.31 | 95.64 | 48.33 |

### Linear heads

| Method | Macro F1 | AUROC | ECE | Gray 96 | Scale | Drift | Adversary | Probe | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../reports/shortcut_mitigation/baseline.json) | 0.5982 | 0.9727 | 0.0262 | 6.92 | 8.05 | 7.49 | — | — | — |
| [Width weighting](../reports/shortcut_mitigation/width.json) | 0.6127 | 0.9723 | 0.0348 | 7.07 | 7.25 | 7.16 | — | — | — |
| [Background](../reports/shortcut_mitigation/background.json) | 0.6149 | 0.9714 | 0.0384 | 3.99 | 8.02 | 6.01 | — | — | — |
| [Scale](../reports/shortcut_mitigation/scale.json) | 0.6011 | 0.9721 | 0.0236 | 9.39 | 5.91 | 7.65 | — | — | — |
| [Mixed](../reports/shortcut_mitigation/mixed.json) | 0.6117 | 0.9718 | 0.0339 | 4.25 | 6.21 | 5.23 | — | — | — |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.5993 | 0.9713 | 0.0320 | 3.27 | 5.66 | 4.47 | — | — | — |

The 1,000 grade-stratified bootstrap draws reuse the same validation indices across methods and seeds. Intervals condition on fitted models and probes. They omit retraining uncertainty, unknown patient clustering and adjustment for multiple comparisons. Repeated use of this validation set makes the comparisons exploratory. A separate acquisition source would help test whether the observed ranking generalizes.

## Reproduce

From the repository root, use the training environment, original cache and saved heads from the [linear](shortcut-mitigation.md#reproduce) and [GRL](gradient-reversal.md#reproduction) runs. The comparison checks all earlier means against the GRL report and replays each clean validation result. The figure only requires the tracked aggregate comparison.

```bash
python -m modules.diabetic_retinopathy.training.train_grl --multistep
python -m modules.diabetic_retinopathy.evaluation.compare_multistep
python -m modules.diabetic_retinopathy.evaluation.plot_multistep
python -m pytest -q
```

To repeat one arm, use `--arms alt5_paired_grl20` instead of `--multistep`. The new checkpoints use separate names under `data/processed/diabetic_retinopathy/mitigation/` and stay outside Git. The domain loss recorded in each epoch uses the updated adversary on the same training batch. Use the held-out validation probes to assess width recovery.
