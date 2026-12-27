# Grouped v2 shortcut mitigation protocol

Design fixed before fitting the heads. This is a validation study. Do not open the test images or choose a model on test metrics.

## Data and budget

Use the reviewed primary records (2,229 train, 560 validation). Verify each decoded image against the manifest. Use 224×224 RGB, ImageNet normalization and the frozen torchvision ResNet50 IMAGENET1K_V2 in evaluation mode. Never initialize from a historical DR run. Store pooled 2,048-dimensional embeddings locally, tied to the split, row order, preprocessing, view and weight hash.

Fit a new five-way linear head per arm and seed (10, 20, 30, 40, 50). Use 30 epochs, shuffled batches of 64 source images, AdamW (learning rate 0.003, weight decay 0.01), cosine decay and inverse square root class weights calculated on train. Keep final weights, with no validation-based stopping or temperature fitting. Pair initialization and training order across arms. Use two views per source per update and average their supervised losses. Duplicate the original where there is no augmentation. The optimizer budget is matched. Feature extraction costs differ.

## Arms

1. Baseline with originals only.
2. Width reweighting on originals. Upweight unusual grade and field-width combinations with a capped ratio of marginal to within-grade width frequency. Use bins below 170 px, 170–189 px and at least 190 px, measured at red threshold 25. Preserve each grade's total weight.
3. Background augmentation. Pair the original with a neutral gray fill sampled from 12–80 on the conservative [exterior mask](shortcut-audit.md).
4. Scale augmentation. Pair the original with the whole image area-resampled to 180–212 px and centered on black. This avoids cropping but can blur small structures.
5. Mixed augmentation. Alternate background and scale by epoch.
6. Mixed augmentation with a consistency penalty of 0.2 times the mean squared difference of the two centered logit vectors.

Sample one fixed augmented view per training record per transformation, with seed 10. Validation gets deterministic interventions only. Neither width nor the outline is a head input.

## Decision rule

Report means across the five single models. Compare clean macro F1, quadratic weighted kappa, AUROC for grade ≥2, calibration (10-bin top-label ECE and multiclass Brier score), confusion counts and width strata. Use the sum of probabilities for grades 2–4 as the binary score. Define flag flips from argmax crossing grade 2 as in the audit.

The primary robustness measure is the mean of two mean absolute changes in that binary score, one for exterior gray 96 on eligible images and one for a centered reduction to 196 px on all images. Also report gray 32, grade and flag flips, and a destructive outline-only control. Scale sensitivity includes resolution changes. Outline-only AUROC is diagnostic and has no optimization target.

Shortlist only arms within 0.01 of the baseline mean clean macro F1 and AUROC or better, with lower mean drift on **both** primary interventions. Rank those by the primary measure. These are exploratory tolerances, not clinical thresholds. Keep the baseline if none qualify. Report paired, grade-stratified bootstrap intervals over validation images, reusing each draw across seeds and arms. These intervals condition on trained models, omit unknown patient clustering and do not correct for multiple comparisons. Require independent evaluation before any deployment decision.
