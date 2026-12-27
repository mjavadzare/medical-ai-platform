# Alternating field-width adversary protocol

This exploratory follow-up uses the [previous GRL study](grl-protocol.md). Its validation results are already known. This plan precedes fitting the alternating arms. Use the same frozen ResNet50 embeddings for 2,229 training records and 560 validation records. Keep the 697 Grouped v2 test images sealed.

## Intervention

Run the full combination of two recipes (originals only or mixed augmentation with consistency), two maximum reversal coefficients (0.05 and 0.20) and two adversary step counts (1 and 5). Use seeds 10, 20, 30, 40 and 50. Keep the same trainable 64-unit projection, linear classifiers, ten-epoch coefficient ramp, batch size 64, learning rate 0.003, weight decay 0.01, cosine decay, class weighting and final checkpoint after 30 epochs. Use the same initial parameters and source order for each seed.

1. Project each paired minibatch once. Train the width classifier with its own AdamW optimizer on the detached original half, using the original field-width bins. Repeat on this same batch for the specified step count.
2. Recompute the width logits with the updated classifier held fixed. Reverse and scale its input gradient. Take one AdamW step on the projection and grade classifier using the previous grade objective plus this reversed signal.
3. Advance both schedules once per epoch. Every run has 1,050 projection updates. The adversary gets 1,050 or 5,250 updates. Additional adversary computation and repeated exposure to each batch are intentional.

## Comparison

The primary contrast is five versus one alternating update at fixed recipe and strength. Comparing one alternating update with simultaneous GRL isolates the order change. Include both previous zero-strength controls and all six earlier linear heads. Zero strength disconnects width training from grading, so verify its equivalence in a unit test.

Evaluate each saved checkpoint on identical validation views. Fit independent standardized balanced ridge width probes to the original training embeddings after the projection and to centered grading logits, as in the prior study. Record the trained adversary's balanced accuracy, the independent hidden probe's balanced accuracy and the absolute gap between them per seed. A smaller gap alone does not imply less recoverable width information.

Use the prior decision rule. For the primary contrast require lower hidden width recovery and smaller probability drift on **both** gray 96 and 196 px scaling, with clean macro F1 and binary AUROC each no more than 0.01 below the one-step counterpart. For replacement also require these criteria against simultaneous GRL and the matched zero control, plus the same drift and grade criteria against the previous linear mixed + consistency selection. Consider only five-step arms for replacement, ranked by mean drift. Otherwise keep the previous selection.

Reuse the 1,000 paired grade-stratified bootstrap samples across heads, seeds and probes. Report point estimates and conditional intervals. They do not cover refitting, unknown patient clustering or repeated use of validation. Check grade flips, width strata, calibration and the artificial outline control as secondary diagnostics. Leave serving and calibration unchanged.
