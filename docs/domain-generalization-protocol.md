# Single-source domain generalization protocol

Fixed after observing the [first IDRiD comparison](external-validation.md) and before training these arms. This is a follow-up on a known external cohort. A new acquisition site would be needed for independent confirmation. No target statistics, labels, adaptation, threshold search or external model selection enter training. Keep the API and 697 APTOS test images untouched.

## Hypothesis and design

If changes in framing act partly as additive shifts in frozen feature space, removing those directions may improve grading under distribution shift. Estimate directions on 2,229 Grouped v2 primary training images only. Use grade labels during fitting to separate shifts from grade imbalance. Use the same fixed projection for every input at inference, without its label, domain or other images.

- **Width** uses five differences of within-grade mean embeddings for fields ≥190 versus <190 pixels, following the prior GroupDRO split. Width is a proxy, not a site identifier.
- **Views** uses ten within-grade mean changes from the same training originals to randomized background and scale edits.
- **Joint** removes the union of both spans. Use an orthonormal basis of the numerical row space and map x to x − (xQ)Qᵀ. Do not center or rescale other components.
- **Random** removes a Gaussian subspace of the joint rank, fixed by seed 10, to control for reduced dimension. **Identity** leaves embeddings unchanged.

Cross all five transforms with the original-view baseline and original-view GroupDRO (η = 0.05) on frozen ResNet50 and DINOv3 CLS. Keep the prior 30 epochs, loss weights, optimizer, schedule and five matched seeds. Verify the three existing identity controls. No hyperparameter sweeps. Removing nuisance means can erase useful signal and cannot ensure independence.

## Evaluation

The primary contrast is **joint vs identity on ResNet50 GroupDRO**, the previous exploratory IDRiD leader, measured by five-grade macro F1. Also report the other three joint vs identity contrasts and compare the primary candidate with the prior DINOv3 mixed cost-sensitive and ResNet50 mixed CE references. Tabulate all 86 historical configurations alongside new results. Do not count repeated controls as new methods.

Use 560 APTOS validation images to measure clean grading, the minimum recall over the ten grade × width groups and average absolute change of grade ≥2 probability under gray-96 (eligible images) and scale edits, equally weighted. Lock strict grade ≥2 and ≥3 cutoffs per seed on validation negatives at the previous ≤5% false-positive budget before scoring IDRiD.

Reuse the [external protocol](external-protocol.md) and 507-image cohort. Report classification, calibration, grade errors and achieved sensitivity and specificity. Repeat macro F1 on all 516, both original partitions and the geometric sensitivity subset. Use the same 1,000 paired bootstrap draws stratified by partition and grade, averaging matched seed differences per draw. Intervals are descriptive, conditional on fitted models and observed counts, with no adjustment for repeated comparisons, prior exposure to this cohort or unobserved patient clustering. Report negative results and separate improvements in invariance from improvements in grading.
