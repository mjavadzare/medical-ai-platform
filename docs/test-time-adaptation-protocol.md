# Online test-time adaptation protocol

Fixed after seeing the [multi-source benchmark](multisource.md) and before computing adapted target scores. Both targets are known. This follow-up is exploratory. No changes to serving, APTOS test access, threshold selection or encoder training.

## Prediction boundary

Use the exact cached Messidor-2 (350) and balanced DDR (250) inputs separately. Evaluate each fitted head in five deterministic random stream orders (NumPy seeds 101–105), shared across methods and training seeds. Also report the stored order separately because DDR was sampled in grade blocks. Do not infer deployment chronology from either. Reset state for every head, order, cohort and method. Emit a prediction for each batch of 16, including the first and final partial batches, **before** any update using that batch. Adaptation receives features and model parameters only. It has no target labels, grade counts, cutoffs or evaluation metrics. Leave the head and encoder unchanged.

Compare six existing models at training seeds 10, 20, 30, 40 and 50. Use pooled and source GroupDRO for both ResNet50 and DINOv3 CLS, plus APTOS-only ResNet50 width GroupDRO and DINOv3 views projection with width GroupDRO. Replay and verify static results and locked APTOS cutoffs. Include the 83 historical static results in the same table.

## Methods

- Static uses the frozen logits.
- Mean alignment subtracts the running target-minus-training feature mean, scaled by n/(n+64) for n previously seen images. For a linear head this is exactly a shift of logits by the corresponding difference in mean logits.
- Diagonal alignment interpolates toward features centered on the running mean, rescaled by training SD divided by running SD (floor 0.000001, ratio clipped to [0.5, 2]) and translated to the training mean. Use population moments and the same shrinkage. Both alignment methods use training inputs in their original proportions after any fixed projection.
- Entropy updates a five-dimensional additive logit bias from a zero start with one gradient step per completed batch on mean prediction entropy. Information maximization subtracts the entropy of batch-mean probabilities from that loss. Both use step size 0.5, decay of 0.02 on the bias each update and a unit Euclidean norm cap. Neither updates model weights or normalization layers.

## Comparison

Primary contrast is mean alignment minus static macro F1 for DINOv3 source GroupDRO on Messidor-2. For this contrast on both cohorts, replay 1,000 grade-stratified bootstrap streams, shuffling each draw (seed 10) before any adaptation. Resample the same images for each training seed and method. Recompute causal state in every draw. Report percentile intervals of seed-averaged differences. These intervals include stream order variation and condition on fitted heads and grade composition. They omit patient clustering, refitting, past cohort exposure and multiplicity.

All other contrasts are descriptive. Report mean metrics over training seeds and randomized orders, with the range of seed-averaged macro F1 across orders. Reuse strict APTOS thresholds for grade ≥2 and ≥3 decisions. Compare calibration, severe misses and dominant predicted class share. Rerun streams after removing perceptual candidates before adaptation. Report each target separately and do not select a production model.
