# Ordinal and severity-aware learning protocol

This exploratory plan precedes fitting the new models. Prior validation results are known, including a post hoc review of grade ≥3 scores for six previous methods. The 697 Grouped v2 test images stay reserved. No changes to serving, calibration or triage.

## Design

Reuse the [linear study](mitigation-protocol.md) frozen ImageNet ResNet50 features, 2,229 training and 560 validation primaries, inverse square-root grade weights normalized to mean one, shuffle seeds 10, 20, 30, 40, 50, AdamW (0.003, weight decay 0.01), cosine decay, batches of 64 sources and final epoch 30. Compare each objective on originals (duplicated) and paired views (original plus alternating background and scale, starting with background). For pairs add 0.2 times the previous centered logit consistency loss on the five classes, using log probabilities for ordinal heads. Keep supervision on both views.

Replay the existing cross-entropy (CE) controls `baseline` and `consistent`. Check that the training path reproduces CE. Eight new objectives × two recipes × five seeds give 80 heads. Use identical five-logit initializations where shapes agree. Rank heads differ in capacity and parameterization.

| Objective | Supervision |
| --- | --- |
| Focal | CE times (1 − probability of source grade)² |
| CORAL | One linear score, four ordered cutpoints, mean binary CE for grades ≥1 through ≥4 |
| CORN | Four conditional logits. For threshold k include only y ≥ k−1, divide summed weighted losses by the number of eligible decisions in the batch |
| CDF² | Sum of four squared cumulative probability errors (squared EMD loss) |
| Cost | CE + expected absolute grade distance, doubled for true ≥3 predicted <3, divided by four |
| CE + ordinal | CE + mean binary CE over all four cumulative thresholds |
| CE + severity | CE + binary CE for grade ≥3 |
| Joint | CE + both auxiliary losses above |

Derive auxiliary logits from the same five class probabilities so all tasks update the grade classifier even with the encoder frozen. The joint loss deliberately emphasizes the ≥3 boundary twice. Compare it with both single-task additions. Use survival differences for [CORAL](https://arxiv.org/abs/1901.07884) and products of conditional probabilities for [CORN](https://arxiv.org/abs/2111.08851). Use argmax of the resulting grade probabilities for every method.

## Evaluation and selection

Replay all 34 earlier methods and verify the published clean, subgroup and stress-test means. For each seed measure

- **Grade MAE** on exact argmax predictions (primary, lower is better), quadratic weighted kappa, macro F1, calibration error, grade ≥2 AUROC and worst exact-grade recall over the ten [grade × width groups](groupdro-protocol.md).
- **Average precision (AP)** for true grade ≥3 using P(3) + P(4) (key severity endpoint), AUROC, Brier score, counts of undercalls to <3 and <2, and sensitivity and specificity of the argmax rule.
- For a separate descriptive operating point, make five fixed grade-stratified validation folds (shuffle seed 10). For each held fold, use the other four folds' negative scores to allow at most 5% false positives there. Break cutoff ties conservatively. Pool held decisions before calculating sensitivity and achieved specificity. This internal cross-fit estimates a threshold policy. It provides no independent calibration or guaranteed specificity.
- Mean absolute probability drift at both ≥2 and ≥3, averaging the gray 96 and scale tests as in the previous study. Report both components.

Average metrics over five seeds. Pair each new arm with its own CE control and with the stability reference `consistent`. Use 1,000 identical grade × width stratified bootstrap draws across seeds and methods for MAE, AP, macro F1 and drift differences. Use percentile 95% intervals, conditional on fitted models. No multiplicity, refitting, patient clustering or repeated selection adjustment. Keep threshold metrics descriptive.

A candidate must reduce MAE and increase AP versus both controls, lose at most 0.01 in macro F1 and grade ≥2 AUROC versus each, and avoid increasing either mean drift endpoint versus `consistent`. Use point estimates. Prefer lower MAE then higher AP. Retain `consistent` if none passes. This is a research shortlist only.
