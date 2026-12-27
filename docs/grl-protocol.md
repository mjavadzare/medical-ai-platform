# Gradient reversal study protocol

This extension follows the [six linear heads](mitigation-protocol.md). The design is fixed before training the new arms. Validation results from the earlier experiment are known, so comparisons are exploratory.

## What changes

Keep the same Grouped v2 training and validation embeddings, optimizer, scheduler, 30 epochs, batches, five seeds, grade weighting, final checkpoint rule and stress tests. Keep the 697 test images sealed. The ImageNet ResNet50 remains frozen. Insert a trainable 2048 → 64 projection, layer normalization and GELU before a linear grade classifier. A separate linear adversary receives the same hidden representation through gradient reversal. An adversary attached directly to frozen features would have no trainable upstream parameters to change.

Train six arms in a 2 × 3 design. Pair initial parameters and data order by seed.

- Use either the original-only recipe or mixed augmentation plus consistency from the previous study.
- Within each recipe use maximum reversal strengths 0 (control), 0.05 and 0.20. Increase the coefficient linearly over the first ten epochs, then hold it fixed. The control fits the adversary but blocks its gradient into the projection.
- Predict original field width below 170 px, 170–189 px or at least 190 px, measured with the same threshold-25 silhouette. Apply inverse-frequency cross-entropy only to originals. Do not assign original width labels to resized views.
- Minimize the ordinary grade objective for both views. The adversary minimizes its own loss with full gradients. Only the projection receives the negative, scaled adversarial gradient. Grading never requires width or a label at inference.

## Evaluation and selection

Fit a fresh balanced ridge classifier (alpha 1, standardized on train) to predict width bins from original training representations after each run. Measure balanced accuracy on validation. Also probe the five per-image mean-centered grade logits for all twelve arms. This common output probe and the 64-dimensional hidden probe measure different quantities. A trained adversary performing poorly alone does not establish invariance. Width is correlated with grade, so decoding width cannot by itself identify a causal shortcut.

The primary GRL comparison is each nonzero arm against its same-recipe zero control. Require lower hidden width probe accuracy, less probability drift on **both** gray 96 and 196 px scaling, and clean macro F1 and binary AUROC each within 0.01 of control or higher. For a replacement of the previous mixed + consistency linear head also require both drifts to decrease and the same clean tolerances relative to that prior selection. Rank qualifying arms by average drift. Otherwise retain the previous selection. These are point-estimate rules for deciding what to study next.

Report all twelve arms, including clean performance, outline-only AUROC, calibration, both drifts and paired changes. Reuse 1,000 grade-stratified bootstrap draws across arms and seeds, conditioning on fitted models and probes. Do not interpret these intervals as correcting for selection, unknown patient clustering or prior use of validation. No deployment or test-set evaluation is part of this comparison.
