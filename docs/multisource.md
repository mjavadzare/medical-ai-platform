# Multi-source domain generalization

Adding IDRiD training images helped DINOv3 grade the Messidor-2 sample. That improvement did **not** carry over to a balanced DDR sample. In the [prespecified primary comparison](multisource-protocol.md), ResNet50 source GroupDRO gained 0.0159 macro F1 over the earlier width GroupDRO on Messidor-2. Its paired 95% interval, −0.0240 to +0.0632, includes zero.

[All 83 methods](../reports/multisource/summary.csv) · [Source scores and thresholds](../reports/multisource/source.json) · [Target scores, confusion matrices and intervals](../reports/multisource/comparison.json)

![Paired macro F1 differences on the two held-out datasets](../reports/multisource/comparison.png)

## What changed?

- **The strongest Messidor-2 result was a secondary finding.** DINOv3 source GroupDRO reached 0.4390 compared with 0.3059 for width GroupDRO. Simple pooling achieved 0.3924 and equal weighting reached 0.4355. The small gap between equal and adaptive weighting gives little reason to attribute the whole gain to adaptive weighting.
- **DDR changed the ranking.** DINOv3 source GroupDRO reached 0.3015 versus 0.3057 for width GroupDRO. The prior DINOv3 views projection with width GroupDRO led this sample at 0.3678. These ranks are descriptive. Both targets remain evaluation-only, and deployment is unchanged.
- **Higher macro F1 came with missed severe cases.** At the locked grade ≥3 cutoffs, DINOv3 source GroupDRO had 54.55% sensitivity and 100% specificity on Messidor-2. Pooled DINOv3 reached 80.91% and 97.07%. There are only 22 positives. The two sensitivities reflect different achieved specificities. The 100% point estimate does not establish a zero false-positive rate in practice.
- **Argmax predictions often favored grade 0.** On Messidor-2, ResNet50 width GroupDRO predicted grade 0 on an average 346 of 350 images, compared with 204 actual grade-0 images. DINOv3 source GroupDRO predicted grade 0 on 242.4. It correctly identified just 10.7% of grade 1 and 14.3% of grade 4. On balanced DDR it predicted grade 0 on 149.6 of 250 images, compared with 50 actual cases. These counts average five seeds.

## Same-image comparison

The table reports five-seed mean macro F1. The two rightmost columns exclude all perceptual hash candidates for a sensitivity analysis. Each target has its own case mix. Compare methods within columns. Only pooled, equal, source GroupDRO and interpolation used two training sources.

| Configuration | APTOS validation | Messidor-2 | DDR | Messidor-2 screened | DDR screened |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · baseline | 0.5982 | 0.2036 | 0.1852 | 0.2272 | 0.1841 |
| ResNet50 · mixed CE | 0.5993 | 0.1586 | 0.1838 | 0.1680 | 0.1835 |
| ResNet50 · width GroupDRO | 0.6130 | 0.1976 | 0.1985 | 0.2169 | 0.1905 |
| ResNet50 · joint + width GroupDRO | 0.5865 | 0.2081 | 0.2328 | 0.2329 | 0.2295 |
| ResNet50 · random + width GroupDRO | 0.6075 | 0.2011 | 0.1982 | 0.2229 | 0.1904 |
| ResNet50 · pooled | 0.6003 | 0.1943 | 0.2339 | 0.2115 | 0.2325 |
| ResNet50 · equal | 0.6120 | 0.2127 | 0.2427 | 0.2422 | 0.2421 |
| ResNet50 · source GroupDRO | 0.5958 | 0.2135 | 0.2365 | 0.2429 | 0.2355 |
| ResNet50 · interpolation | 0.5787 | 0.1894 | 0.2269 | 0.2042 | 0.2248 |
| DINOv3 · baseline | 0.6325 | 0.2978 | 0.2963 | 0.3371 | 0.2982 |
| DINOv3 · mixed cost | 0.6357 | 0.2967 | 0.3046 | 0.3325 | 0.3102 |
| DINOv3 · width GroupDRO | 0.6294 | 0.3059 | 0.3057 | 0.3317 | 0.3013 |
| DINOv3 · views + width GroupDRO | 0.6253 | 0.2888 | 0.3678 | 0.3072 | 0.3594 |
| DINOv3 · pooled | 0.6387 | 0.3924 | 0.3003 | 0.4247 | 0.2969 |
| DINOv3 · equal | 0.5821 | 0.4355 | 0.2964 | 0.4680 | 0.2956 |
| DINOv3 · source GroupDRO | 0.5811 | 0.4390 | 0.3015 | 0.4583 | 0.3029 |
| DINOv3 · interpolation | 0.5903 | 0.4225 | 0.2926 | 0.4461 | 0.2925 |

The ranking of the two leading Messidor-2 methods reversed after screening. DINOv3 equal weighting reached 0.4680 versus 0.4583 for source GroupDRO. Both remained above the matched single-source width GroupDRO (0.3317). Removing perceptual matches also changes the composition of the sample.

### Paired macro F1 differences

Each entry shows the first method minus the second, with its 95% interval. For each target, 1,000 image bootstrap draws preserve grade counts and use identical images across methods and seeds. Intervals condition on the fitted heads. They omit patient clustering, model refitting and multiplicity adjustment.

| Candidate | Reference | Messidor-2 | DDR |
| --- | --- | ---: | ---: |
| ResNet50 · source GroupDRO | ResNet50 · width GroupDRO | 0.0159 [-0.0240, 0.0632] | 0.0380 [-0.0128, 0.0886] |
| DINOv3 · source GroupDRO | DINOv3 · width GroupDRO | 0.1332 [0.0526, 0.2099] | -0.0042 [-0.0449, 0.0379] |
| ResNet50 · pooled | ResNet50 · baseline | -0.0094 [-0.0285, 0.0052] | 0.0487 [0.0093, 0.0911] |
| DINOv3 · pooled | DINOv3 · baseline | 0.0946 [0.0285, 0.1682] | 0.0040 [-0.0327, 0.0390] |
| ResNet50 · equal | ResNet50 · pooled | 0.0184 [-0.0124, 0.0633] | 0.0088 [-0.0088, 0.0303] |
| ResNet50 · source GroupDRO | ResNet50 · pooled | 0.0192 [-0.0136, 0.0641] | 0.0026 [-0.0207, 0.0278] |
| ResNet50 · interpolation | ResNet50 · pooled | -0.0048 [-0.0143, 0.0012] | -0.0070 [-0.0339, 0.0198] |
| DINOv3 · equal | DINOv3 · pooled | 0.0431 [0.0079, 0.0808] | -0.0040 [-0.0301, 0.0216] |
| DINOv3 · source GroupDRO | DINOv3 · pooled | 0.0467 [0.0091, 0.0898] | 0.0012 [-0.0247, 0.0332] |
| DINOv3 · interpolation | DINOv3 · pooled | 0.0301 [-0.0179, 0.0782] | -0.0077 [-0.0357, 0.0203] |

### Severity and calibration

Values below use the original target samples and grade ≥3 cutoffs fixed on APTOS. MAE is the mean absolute grade error. ECE is ten-bin top-label expected calibration error. The [CSV](../reports/multisource/summary.csv) also includes QWK, AUROC and Brier scores. The AUROC column with no suffix uses grade ≥2.

| Method | Target | Sensitivity (%) | Specificity (%) | MAE | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet50 · width GroupDRO | Messidor-2 | 5.45 | 99.70 | 0.7514 | 0.3138 |
| ResNet50 · width GroupDRO | DDR | 24.80 | 98.67 | 1.5480 | 0.5878 |
| ResNet50 · source GroupDRO | Messidor-2 | 14.55 | 99.27 | 0.7326 | 0.2639 |
| ResNet50 · source GroupDRO | DDR | 33.40 | 98.00 | 1.3640 | 0.5277 |
| DINOv3 · width GroupDRO | Messidor-2 | 64.55 | 97.62 | 0.6994 | 0.0796 |
| DINOv3 · width GroupDRO | DDR | 49.60 | 94.67 | 1.0864 | 0.3120 |
| DINOv3 · pooled | Messidor-2 | 80.91 | 97.07 | 0.4971 | 0.1328 |
| DINOv3 · pooled | DDR | 53.20 | 95.33 | 1.1360 | 0.4074 |
| DINOv3 · source GroupDRO | Messidor-2 | 54.55 | 100.00 | 0.5451 | 0.0576 |
| DINOv3 · source GroupDRO | DDR | 39.80 | 96.00 | 1.1056 | 0.3428 |

## Data and controls

Training combined 2,229 APTOS Grouped v2 primary rows with 405 clean rows from the [IDRiD training partition](external-validation.md). The IDRiD test partition contributed no training examples. IDRiD served as an external benchmark in earlier work, so those scores cannot measure transfer for the new heads. The 697 APTOS test images remain reserved.

We used frozen ResNet50 and DINOv3 CLS. Each of four recipes ran for 30 epochs with AdamW and the same five seeds. Pooling used inverse square-root grade frequency. Equal weighting assigned equal total weight to each of ten dataset × grade cells. GroupDRO updated that mass from full training-cell risks each epoch with step size 0.05. Interpolation used equal weights and mixed each training embedding with a random same-grade example from the other source, with donor fraction uniform from 0 to 0.5. The two-source runs had more optimizer steps per epoch than single-source controls. Comparisons against pooling isolate weighting or mixing more closely.

We replayed 75 distinct historical configurations using these same two readouts and added eight new configurations. The APTOS validation set of 560 images provided per-head thresholds at a maximum 5% false-positive rate for each grade boundary. No target statistics entered fitting. The images were resized as full RGB frames to 224 × 224 using Lanczos and the existing normalization.

- [Messidor-2 audit](../reports/multisource/messidor2_audit.json) covers the 350-image [OctoMed test split](https://huggingface.co/datasets/OctoMed/Messidor2/tree/3eeccdd1f2cbe17e9129fed2a7a9fe455cf39346). We used the mirror's answer labels only. The [official collection](https://www.adcis.net/en/third-party/messidor2/) does not provide reference grades. We acknowledge the LaTIM laboratory and the Messidor program partners for providing these images.
- [DDR audit](../reports/multisource/ddr_audit.json) covers a deterministic sample of 50 images per grade from the [DDR test partition](https://huggingface.co/datasets/ctmedtech/DDR-dataset/tree/50541319cfcdc963e3edc8b15508bc822d6b3ab5/DR_grading) described by [Li et al.](https://doi.org/10.1016/j.ins.2019.06.011). Ungradable images were excluded. This stress test cannot estimate population prevalence or performance on the full DDR dataset.
- No exact RGB duplicates were found within either target or against 3,662 APTOS manifest hashes and 405 IDRiD training images. Perceptual hash distance ≤4 flagged 134 Messidor-2 and 35 DDR images through within-target or source matches. These are candidates only. Excluding their endpoints leaves 216 and 215 images respectively. Patient independence, other near matches and pretraining exposure remain uncertain.

## Reproduce

First reproduce the [single-source study](domain-generalization.md#reproduce), including IDRiD caches and historical heads. Use the same environment with requirements-external.txt. Follow the original data-use terms for [Messidor-2](https://www.adcis.net/en/third-party/messidor2/) and [DDR](https://github.com/nkicsl/DDR-dataset). Images, embeddings and checkpoints remain local.

```bash
python -m modules.diabetic_retinopathy.training.multisource_data
python -m modules.diabetic_retinopathy.training.train_multisource
python -m modules.diabetic_retinopathy.evaluation.ddr_sample
python -m modules.diabetic_retinopathy.evaluation.multisource_targets --download
python -m modules.diabetic_retinopathy.evaluation.compare_multisource
python -m modules.diabetic_retinopathy.evaluation.plot_multisource
python -m pytest -q
```

The chart and report checks run from committed aggregates without accessing images. The scoring command requires the frozen heads and feature caches.
