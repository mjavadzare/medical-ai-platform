# Explicit lesion supervision and artifact adjustment

**Keep constrained referral as the reference.** The prespecified adjusted model passed the EyePACS screen. It missed the overcall limit on ODIR and recovered no severe case on Tianjin. Simple fusion was a better candidate for follow-up on the observed tradeoff. Its results are exploratory because this comparison informed that recommendation.

[Protocol](explicit-lesions-protocol.md) · [Mask audit](../reports/explicit_lesions/masks.json) · [Training](../reports/explicit_lesions/training.json) · [Comparison](../reports/explicit_lesions/comparison.json) · [870 aggregate runs](../reports/explicit_lesions/runs.csv)

![Severe misses and overcalls by method and site](../reports/explicit_lesions/comparison.png)

## Same patients and referral budget

Each cell shows **misses among severe patients / overcalls among non-severe patients**, in percent, averaged across five matched seeds. Grades 3 and 4 are severe. The queue sends 458 of 2,288 EyePACS patients, 100 of 500 Tianjin patients and 297 of 1,485 ODIR patients. We reproduced all 17 prior methods on six screens. The previous blend uses its own queue and can promote retained cases.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Constrained | 18.51 / 21.73 | 57.14 / 7.30 | 26.59 / 13.53 |
| Previous blend and rescue | 16.69 / 25.54 | 54.29 / 9.70 | 21.71 / 18.57 |
| Weak complementary specialist | 17.52 / 23.41 | 57.14 / 14.69 | 25.85 / 14.38 |
| DINOv3 probe | 18.18 / 21.95 | 57.14 / 7.46 | 25.61 / 14.03 |
| Simple fusion | 16.53 / 22.46 | 57.14 / 7.59 | 22.20 / 15.00 |
| Adjusted fusion (primary) | 16.69 / 22.57 | 57.14 / 7.38 | 21.22 / 18.28 |
| Adjusted with miss-risk queue | 15.70 / 25.28 | 57.14 / 8.88 | 12.20 / 21.70 |

### Primary paired changes from constrained referral

Rates use percentage points with paired 95% percentile intervals. Cost is the fraction of incorrect grades plus four times the fraction of all patients with a severe miss. Severe-to-zero rates remained unchanged.

| Site | Severe miss change | Overcall change | Mean cost before → after |
|---|---:|---:|---:|
| EyePACS | −1.82 [−3.31, −0.66] | +0.85 [0.63, 1.10] | 0.7781 → 0.7764 |
| Tianjin | 0.00 [0.00, 0.00] | +0.08 [0.00, 0.24] | 0.7624 → 0.7624 |
| ODIR | −5.37 [−9.27, −2.20] | +4.75 [4.03, 5.35] | 0.7902 → 0.7898 |

The primary specialist recovered 2.2, 0 and 4.4 cases per seed and added 18.4, 0.4 and 66.6 overcalls respectively. The queue never reached the four shared misses among seven severe Tianjin patients. Compared with the weak specialist, adjusted fusion reduced overcalls by 7.30 points there, but the miss rate was unchanged. On ODIR, switching to miss-risk routing further reduced misses at the expense of 117.8 gross new overcalls per seed relative to constrained referral.

Simple fusion reduced misses by 1.98 points [0.83, 3.31] on EyePACS and 4.39 [1.71, 7.32] on ODIR. Overcalls rose by 0.74 and 1.47 points. The overlapping strict subsets showed reductions of 1.59 and 4.92 points. The strict Tianjin cohort contains just one severe case. ODIR labels are keyword proxies. We reranked within each of 2,000 patient bootstrap draws stratified by grade and averaged across paired seeds. Intervals condition on the trained models and observed grade counts without multiplicity adjustment. These development screens cannot certify clinical risk.

## What did the mask model learn?

The [IDRiD segmentation mirror](https://huggingface.co/datasets/MedOtter/IDRiD/tree/ef42758f47852cdd7492bbf092cd6d6fccedabe8) supplies images and four binary lesion masks. We checked file hashes, image identifiers, dimensions and lesion presence. The historical perceptual screen flagged two of 54 training images and one of 27 test images across banks. We excluded these candidates without asserting duplicate identity. There were no exact cross-bank matches. Subject identities across datasets remain unverified.

Each positive pixel marks its enclosing tile on the original 8 × 8 grid. A small U-Net with one downsampling stage and a skip connection predicts four occupancy maps from the [previous 512-pixel descriptors](lesion-specialist.md). The network was trained for 60 epochs on 52 images. Evaluation pools 1,664 tiles across 26 held-out images. Tile average precision measures regional ranking. Pixel boundaries and lesion counts remain unevaluated.

| Lesion | Positive tile fraction | Mean average precision across seeds |
|---|---:|---:|
| Microaneurysms | 0.314 | 0.607 |
| Hemorrhages | 0.239 | 0.420 |
| Hard exudates | 0.316 | 0.748 |
| Soft exudates | 0.034 | 0.070 |

## Did adjustment remove dependence on image appearance?

Use the mean, maximum and top-five mean responses for each lesion in each eye. Pool across eyes by mean and maximum. Combine these features with bilateral mean frozen DINOv3 embeddings after source standardization and scaling each block by the square root of its width. Fit logistic regression on 200 DeepDRiD patients, holding out both fields together for threshold selection. Adjusted fusion first subtracts ridge predictions of each standardized feature from field coverage, brightness, color differences and contrast. Each fold learns preprocessing only from its training patients.

| Site | DINOv3 severe AUROC | Simple fusion | Adjusted | Max absolute score–proxy correlation, simple → adjusted |
|---|---:|---:|---:|---:|
| EyePACS | 0.906 | 0.869 | 0.808 | 0.280 → 0.384 |
| Tianjin | 0.778 | 0.811 | 0.907 | 0.321 → 0.348 |
| ODIR | 0.926 | 0.898 | 0.855 | 0.242 → 0.360 |

The last column averages the maximum absolute Pearson correlation over ten bilateral proxy features per seed. It increased on every main screen. Adjustment reduced severe AUROC by 0.061 on EyePACS and 0.043 on ODIR. The Tianjin increase of 0.096 had an interval spanning zero. Source residualization failed to establish transferable disentanglement. These proxies can also capture real pathology. No causal attribution follows.

For constrained routing the selected threshold was 0.35 for the DINOv3 probe and both fusion models. Lesion-only selection disabled intervention on both queues. Only referred patients called low by both original graders can be promoted. The new rule uses the previous severe grade tie-break and never creates a new miss on the same queue. Higher whole-screen AUROC need not imply more recoveries within this subset.

## Reproduce

Complete the [previous specialist setup](lesion-specialist.md#reproduce), retaining the ordered tile checkpoints. Install the same external-data dependencies. The first command downloads six pinned shards and verifies SHA-256. Raw masks, photos, feature banks and checkpoints stay local. No separate EyePACS holdout or reserved APTOS test outcomes enter training or evaluation.

```bash
python -m modules.diabetic_retinopathy.training.lesion_masks
python -m modules.diabetic_retinopathy.training.explicit_data
python -m modules.diabetic_retinopathy.training.train_explicit
python -m modules.diabetic_retinopathy.evaluation.compare_explicit
python -m modules.diabetic_retinopathy.evaluation.plot_explicit
python -m pytest -q tests/test_explicit_data.py tests/test_explicit_model.py tests/test_explicit_reports.py
```
