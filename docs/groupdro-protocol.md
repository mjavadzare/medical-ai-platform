# GroupDRO protocol for field width and grade

This plan precedes the new fits. The [previous results](conditional-debiasing.md) and split counts are known. This is an exploratory validation study. Keep all 697 Grouped v2 test images sealed.

## Groups

Cross the five source grades with original field width below 190 px or at least 190 px. Merge the two smaller existing bins because the original 15-cell grid has an empty validation cell and several training cells with only 1–3 examples. Use the threshold-25 field estimate on the source image for both views. Width and grade determine training weights and evaluation strata only. The classifier receives image features alone.

| Grade | Train <190 | Train ≥190 | Validation <190 | Validation ≥190 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 317 | 832 | 69 | 218 |
| 1 | 34 | 180 | 12 | 44 |
| 2 | 249 | 340 | 53 | 95 |
| 3 | 33 | 74 | 8 | 19 |
| 4 | 66 | 104 | 18 | 24 |

## Training

Use the same frozen ResNet50 embeddings, five-way linear head, seeds 10–50 in steps of 10, initial parameters, shuffle order, batches of 64, AdamW, cosine decay and 30-epoch final checkpoint as the [linear comparison](mitigation-protocol.md). For both originals and mixed augmentation with consistency, compare fixed equal group mass (η = 0) and two GroupDRO step sizes (η = 0.05 and 0.20). These six configurations give 30 runs. Equal group mass replaces earlier inverse square-root grade weighting in all six. Comparing each dynamic configuration with its fixed control isolates the effect of adaptive weighting.

Start at q = 0.1 per group. During an epoch, weight each source's two-view mean cross-entropy by N q[g] / n[g]. Use a plain minibatch mean without normalizing by the sum of sampled weights. This targets the group-weighted expectation under uniform source sampling. Keep the consistency penalty separate at the previous coefficient. After each epoch, score all training examples at the final epoch weights on that epoch's pair of views. Update q with a softmax of log(q) + η × group mean cross-entropy. This avoids treating missing groups in a minibatch as easy. Only training losses enter this update. Log the group losses and masses actually used for every epoch.

## Evaluation and decision

For each seed take the minimum exact-grade recall across all ten validation cells. Average those minima across the five heads. This is the primary endpoint. Also report cell recalls and sizes, worst group cross-entropy, mean cell recall, macro F1, quadratic kappa, binary AUROC, calibration and the earlier gray 96 and scale stress tests. Recompute the minimum within each of 1,000 paired bootstrap resamples stratified by grade and width. Use identical draws across methods and seeds. These conditional intervals cannot recover unseen outcomes in tiny cells. They omit refitting, patient clustering, selection and repeated validation.

Require higher worst-group recall and macro F1 and binary AUROC each within 0.01 of the matched fixed control or better for an adaptive gain. To replace the prior linear mixed + consistency selection, also meet those same criteria against that selection and avoid increasing either intervention's probability drift. Among passing adaptive methods prefer higher worst-group recall, breaking ties by lower mean drift. Otherwise retain the earlier selection. These are exploratory decision rules. No deployment or test-set selection.
