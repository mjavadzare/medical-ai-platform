# External validation on IDRiD

**The internal ranking transferred poorly.** All 86 configurations had lower five-grade macro F1 on IDRiD than on APTOS validation. Across configurations, Spearman rank correlation for macro F1 was 0.285. These methods share training data and encoders, so the correlation is descriptive.

The [internally selected DINOv3 model](foundation-benchmark.md) scored **0.3598** on IDRiD versus **0.4010** for the earlier ResNet50 reference. The paired difference of −0.0412 had a 95% interval of −0.0881 to +0.0011. The results allow a small difference in either direction and a substantial loss for DINOv3. Its mean absolute grade error was higher by 0.1550 grades (95% interval +0.0702 to +0.2485).

**ResNet50 with GroupDRO on originals (η = 0.05)** had the highest observed external macro F1, 0.4460. This is an exploratory finding among 86 configurations. The preselected model remains fixed, the serving API is unchanged and all 697 APTOS test images remain reserved.

[All configurations in CSV](../reports/external/idrid/summary.csv) · [Per-seed matrices and paired intervals](../reports/external/idrid/comparison.json) · [Protocol and amendment](external-protocol.md)

![Internal and external macro F1 and AUROC with transferred operating points](../reports/external/idrid/comparison.png)

## What changed at fixed cutoffs?

Each of the 430 frozen heads has its own [two cutoffs](../reports/external/idrid/cutoffs.json). We fixed them on APTOS validation before external scoring. A score must strictly exceed the cutoff. With the internal false-positive budget of 5%, the selected model reached 95.11% specificity for grade ≥3 on APTOS. That fell to **78.93%** on IDRiD. No external labels were used to calibrate probabilities, adjust cutoffs or fit models.

On IDRiD the selected model gained 31.18 percentage points of grade ≥3 sensitivity against ResNet50 mixed CE (paired 95% interval +23.42 to +39.61), while losing 15.49 points of specificity (−19.27 to −11.94). These operating points cannot be interpreted as a comparison at equal specificity. Internal cutoff-fit scores reuse the validation negatives and differ from the earlier cross-fitted analysis.

| Prespecified configuration | Sensitivity ≥2 (%) | Specificity ≥2 (%) | Sensitivity ≥3 (%) | Specificity ≥3 (%) |
| --- | ---: | ---: | ---: | ---: |
| DINOv3 CLS · mixed cost | 80.57 | 92.00 | 80.26 | 78.93 |
| ResNet50 · mixed CE | 76.53 | 94.63 | 49.08 | 94.42 |
| ResNet50 · mixed cost | 76.97 | 94.53 | 49.47 | 94.20 |
| DINOv3 CLS · mixed CE | 81.64 | 91.05 | 81.05 | 78.25 |
| DINOv2 patch mean · width | 70.41 | 98.42 | 70.92 | 83.83 |

**Argmax errors tell a different story.** Among 152 grade 3–4 images, DINOv3 assigned a mean of 44.8 below grade 3, compared with 105.4 for ResNet50 mixed CE. But DINOv3 also assigned a mean of 48.6 of 165 grade-2 images to grade 4, compared with 3.4 for ResNet50. For grade 1, it correctly graded only 0.4 of 23 images on average. These counts average five runs on the same cohort. The grade ≥3 cutoff above uses the summed probability of grades 3 and 4, independently of argmax.

## Grading and ranking

The first five rows were specified before scoring. Other rows provide context. Each row averages five matched seeds. MAE measures absolute grade error, QWK is quadratic weighted kappa, AUROC2 ranks grades 2–4 against 0–1, and AP3 is average precision for grades 3–4. Only the first numeric column is internal. Grade ≥3 prevalence was 69/560 on APTOS validation and 152/507 on IDRiD, so average precision is sensitive to changes in case mix.

| Configuration | APTOS F1 | IDRiD F1 | MAE ↓ | QWK | AUROC2 | AP3 | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv3 CLS · mixed cost | 0.6357 | 0.3598 | 0.7992 | 0.6559 | 0.9347 | 0.7959 | 0.0941 |
| ResNet50 · mixed CE | 0.5993 | 0.4010 | 0.6442 | 0.6854 | 0.9367 | 0.7902 | 0.0627 |
| ResNet50 · mixed cost | 0.6085 | 0.4002 | 0.6481 | 0.6865 | 0.9359 | 0.7904 | 0.0717 |
| DINOv3 CLS · mixed CE | 0.6219 | 0.3547 | 0.7972 | 0.6469 | 0.9350 | 0.7951 | 0.0731 |
| DINOv2 patch mean · width | 0.6415 | 0.3047 | 0.8726 | 0.6480 | 0.9365 | 0.7144 | 0.2336 |
| ResNet50 · baseline | 0.5982 | 0.3968 | 0.7022 | 0.6733 | 0.9277 | 0.7667 | 0.0655 |
| ResNet50 · background | 0.6149 | 0.3979 | 0.6903 | 0.6684 | 0.9290 | 0.7723 | 0.0617 |
| ResNet50 · equal groups | 0.6102 | 0.4321 | 0.6824 | 0.7046 | 0.9216 | 0.7660 | 0.0626 |
| ResNet50 · GroupDRO η 0.05 | 0.6130 | 0.4460 | 0.6454 | 0.7106 | 0.9211 | 0.7638 | 0.0499 |
| ResNet50 · mixed CDF² | 0.6015 | 0.3815 | 0.6607 | 0.6880 | 0.9345 | 0.7925 | 0.0517 |
| ResNet50 · conditional 5-step | 0.5853 | 0.3826 | 0.6955 | 0.6579 | 0.9367 | 0.7597 | 0.2690 |
| ConvNeXt V2 · mixed CE | 0.5931 | 0.3858 | 0.7996 | 0.6420 | 0.9370 | 0.7671 | 0.0929 |
| DINOv2 CLS · mixed CE | 0.6227 | 0.3947 | 0.6426 | 0.6912 | 0.9344 | 0.7633 | 0.0872 |
| DINOv3 patch mean · mixed CE | 0.5713 | 0.3286 | 0.8525 | 0.6513 | 0.9280 | 0.7736 | 0.1096 |

### Paired external contrasts

Differences are DINOv3 CLS mixed cost minus the indicated comparator on the same 507 inputs. Each of 1,000 draws resamples within each source partition and grade, applying identical image draws to every method and seed. Intervals condition on the fitted heads and the observed stratum sizes.

| Comparator | Macro F1 change [95% interval] | MAE change [95% interval] | AUROC2 change [95% interval] |
| --- | ---: | ---: | ---: |
| ResNet50 · mixed CE | -0.0412 [-0.0881, 0.0011] | 0.1550 [0.0702, 0.2485] | -0.0020 [-0.0185, 0.0137] |
| ResNet50 · mixed cost | -0.0404 [-0.0880, 0.0022] | 0.1511 [0.0678, 0.2434] | -0.0013 [-0.0177, 0.0138] |
| DINOv3 CLS · mixed CE | 0.0051 [-0.0062, 0.0171] | 0.0020 [-0.0213, 0.0268] | -0.0004 [-0.0012, 0.0005] |
| DINOv2 patch mean · width | 0.0551 [0.0226, 0.0876] | -0.0734 [-0.1535, 0.0091] | -0.0019 [-0.0148, 0.0121] |

## Image audit and sensitivity analysis

We used the [IDRiD grading collection](https://idrid.grand-challenge.org/Data/) by [Porwal et al.](https://doi.org/10.3390/data3030025), obtained from the [pinned CC BY 4.0 mirror](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/tree/6dc04fe342e1051f1e289a7d902359b4140d50e8). The complete 4,288 × 2,848 RGB frames were resized to 224 × 224 with Lanczos and normalized as in the internal benchmark. Both source partitions were held out from training. This analysis does not follow the challenge training protocol.

The [input audit](../reports/external/idrid/audit.json) halted the first run before model scoring. Six pairs were byte-identical in this mirror. The [amended protocol](external-protocol.md) kept one copy per concordant pair and excluded both members of three conflicting pairs, graded 0/3, 1/2 and 3/4. The 0/3 pair crossed the two source partitions. No labels or raw data were changed. The resulting 507 inputs had grade counts of 167, 23, 165, 91 and 61.

No exact RGB overlap or perceptual hash distance ≤4 was found between those inputs and the 3,662 APTOS manifest entries. Within IDRiD, 335 retained pairs met the perceptual threshold. One reached the ten-inlier threshold for a second geometric check, with 162 affine RANSAC inliers. The last column excludes both of its members. All other columns except the primary one use original source rows, including duplicates. The source test subset contains only five examples of grade 1.

| Macro F1 | Primary 507 | All 516 | Source train 413 | Source test 103 | Geometric check 505 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINOv3 CLS · mixed cost | 0.3598 | 0.3563 | 0.3548 | 0.3553 | 0.3612 |
| ResNet50 · mixed CE | 0.4010 | 0.3982 | 0.4000 | 0.3913 | 0.4012 |
| ResNet50 · mixed cost | 0.4002 | 0.3980 | 0.4009 | 0.3868 | 0.4004 |
| DINOv3 CLS · mixed CE | 0.3547 | 0.3522 | 0.3525 | 0.3449 | 0.3561 |
| DINOv2 patch mean · width | 0.3047 | 0.3039 | 0.3113 | 0.2737 | 0.3045 |

**Limits.** This is one external source. The mirror does not provide patient identifiers for clustered analysis. Image checks cannot rule out patient overlap, other near matches or pretraining exposure. Dataset differences include grade mix, acquisition and preprocessing. These results cannot isolate the contribution of the camera or establish clinical readiness. Intervals omit model refitting, patient clustering, selection and multiplicity.

## Reproduction

Start with the [foundation benchmark](foundation-benchmark.md#reproduce) and its local heads and feature caches. Run from the repository root. The first two commands prepare the environment and obtain both versioned Parquet files under `data/external/idrid/`. All input images, embeddings and checkpoints remain local.

```bash
python -m pip install -r requirements-external.txt
python -m modules.diabetic_retinopathy.evaluation.idrid --download --extract
python -m modules.diabetic_retinopathy.evaluation.external_controls
python -m modules.diabetic_retinopathy.evaluation.external_validation
python -m modules.diabetic_retinopathy.evaluation.plot_external
python -m pytest -q
```

The controls command verifies the prior APTOS results before writing the 860 cutoffs. External scoring rechecks the cutoffs and the cohort fingerprint. The final plotting command can regenerate the CSV and chart using only the committed JSON reports. In the CSV, `idrid_auroc` is AUROC2, `idrid_auroc3` is AUROC for grades 3–4, and sensitivities and specificities are fractions.
