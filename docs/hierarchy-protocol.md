# Hierarchical consistency learning protocol

Freeze before fitting. Use the [multi-view experiment](multiview.md) at 74927b9 as the control. The same 100 DeepDRiD validation patients have already informed development. This is exploratory. No changes to serving or use of the 697 reserved APTOS test images.

## Primary question

Does a consistency loss reduce disagreement at the grade 3 boundary between the patient prediction and the higher predicted eye grade? Compare the mass loss at weight 0.5 with the previous joint model. Use the original direct severity score on the Atto patient head and delegate all four fields of the 20 highest priority patients to the corresponding DINOv3 joint model. Use the original stable tie order. Both patient and eye predictions come from the selected model. Use independent argmax decisions for the primary endpoint.

Report the paired difference in the fraction of patients with disagreement, new minus previous, averaged over the five seeds. Resample whole patients 2,000 times with replacement (seed 42). Preserve input order at ties, rerank referrals inside each draw, and use the same indices across models and seeds. Report percentile 95% intervals conditional on fitted models. Also estimate paired changes in patient and eye MAE, patient severe undercall and overcall counts per 100 patients, and the previous cost per patient. A consistent decision can still be wrong.

## Training and controls

Keep the two frozen encoders, training-only normalization, 200 screened training patients, four views per patient, joint architecture, initialization, batches, optimizer, epochs and five seeds fixed. Verify reproduction of the original joint checkpoints before training new heads. Add a penalty to the existing mean of the eye and patient ordinal losses.

- **Mass** at weights 0.1, 0.5 and 1.0. Minimize the negative log of the summed product of the three head probabilities over all 25 triples (left, right, max(left, right)). The product is a modeling choice and can favor sharper predictions.
- **CDF** at weight 1.0. Match the four patient cumulative probabilities to the products of the corresponding eye CDFs with summed squared differences. This approximation treats the eyes as conditionally independent.
- **Bounds** at weight 1.0. Penalize squared violations of the four intervals [max(0, left CDF + right CDF − 1), min(left CDF, right CDF)]. This leaves the dependence between eyes unspecified.

Report all 50 new fits. Test both encoders alone, confidence and direct referral, and a control retaining the old direct assignments. Keep both hard decision controls separate from the learned effect. After direct routing, either take the higher eye decision or choose the highest-product feasible triple. Apply each to both original and primary models. These controls guarantee agreement by construction. Compare earlier late pooling, eye maximum and joint results on identical patients. Report grade errors, MAE, QWK, macro F1, severe undercalls and overcalls, weighted cost and disagreement. Include the subgroup with unequal true eye grades. All secondary contrasts are descriptive. No selection on evaluation results.
