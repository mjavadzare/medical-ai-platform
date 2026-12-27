# Grade-conditioned adversarial training protocol

This exploratory study follows the [multi-step comparison](multistep-adversary.md). The earlier validation results and cell counts are known. These choices precede fitting any conditional heads. Retain the Grouped v2 primary partitions, frozen ResNet50 embeddings, 2,229 training images and 560 validation images. Keep all 697 test images sealed.

## Training

Replace the pooled width classifier with five linear three-bin classifiers sharing the 64-dimensional projection. Initialize all five with the pooled weights and bias. The true source grade selects a block for the original image's auxiliary loss only. Grading and inference receive no grade or width metadata. Keep the original global inverse-frequency width weights to isolate routing and avoid extreme weights for rare grade–width cells. Do not omit any grade or width during training.

Match the two recipes (original or mixed + consistency), two gradient reversal strengths (0.05 or 0.20), and two update modes (simultaneous or five detached adversary steps before the projection step). Retain the earlier seed list, shuffle order, 30 epochs, AdamW parameters, schedules and final checkpoint rule. This gives eight arms and 40 runs. Compare each directly with its pooled counterpart. Check equivalent grade weights at zero reversal strength on synthetic data. A grade-specific classifier increases auxiliary parameter count, so changes cannot be attributed to conditioning independently of that extra capacity.

## Measuring width within a grade

Use width bins below 170 px, 170–189 px and at least 190 px, unchanged from earlier work. Some grade–width cells have one or two records, and one validation cell is empty. For this diagnostic only, select the two most frequent training bins per grade. Fit a separate standardized, class-balanced ridge probe (alpha 1) per grade on original training examples in those bins. Report equal-weight mean balanced accuracy over five grades and individual grade scores. Chance is 50%. Evaluate both 64-dimensional hidden features where available and the five centered grade logits for all heads. Use identical 1,000 paired resamples within the retained grade–width cells across seeds and arms. This diagnostic uses known grades for stratification. It does not measure clinical accuracy.

Use the full validation set for clean grading, original three-bin probes, scale changes and outline controls. Gray 96 drift uses the original eligible subset. Preserve the paired grade-stratified bootstrap for those comparisons. Do not compare the grade-informed adversary's own accuracy directly to a pooled adversary as evidence of invariance.

## Decision

For a matched improvement, require lower within-grade hidden probe accuracy, lower probability drift under both gray 96 and scale 196, and clean macro F1 and AUROC each no more than 0.01 below its pooled counterpart. For replacement, require the same criteria against the corresponding zero-strength projection control and lower drift under both interventions with the same grading tolerances against the previous linear mixed + consistency selection. Rank eligible arms by mean drift. Otherwise retain the prior selection.

These point-estimate rules are exploratory. Intervals condition on fitted models and probes and omit patient clustering, refitting, repeated validation and multiple comparisons. Do not deploy or calibrate on this comparison.
