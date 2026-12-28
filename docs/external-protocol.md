# External validation protocol · IDRiD

## Amendment after the duplicate gate, before external scoring

The initial input check halted extraction. Comparing the original JPEG bytes revealed six duplicate pairs in this mirror. Three pairs disagreed on grade, including one train/test pair labeled 0 and 3. Keep one copy of each concordant pair in pinned row order. Exclude both members of conflicting pairs without adjudication. The primary cohort is now 507 distinct inputs. Repeat scoring on all 516 source rows and each original partition as descriptive sensitivity analyses. Use only the cleaned cohort for bootstrap inference. Do not count the repeated rows as independent observations. The gate still stops on APTOS overlap or any unreviewed duplicate pattern. This amendment supersedes the original population rule below. No external model scores were available when the rule changed.

### Additional image audit

The 507 retained inputs produced 335 low-distance within-source pairs. Before scoring, add an exploratory geometric check using the [previous pair review](dataset.md) SIFT and affine RANSAC settings, direct and mirrored. If at least ten inliers occur, report a separate sensitivity analysis excluding both endpoints. Keep the primary cohort fixed. This screen cannot determine patient identity.

## Original design

Fixed before external model scoring. The [internal validation results](foundation-benchmark.md), external source metadata and grade counts are known. The 697 APTOS Grouped v2 test images remain reserved. Leave deployment unchanged.

## Population

Use all 516 images from the [IDRiD disease grading collection](https://idrid.grand-challenge.org/Data/) described by [Porwal et al.](https://doi.org/10.3390/data3030025), via the [CC BY 4.0 mirror](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/tree/6dc04fe342e1051f1e289a7d902359b4140d50e8). Verify both Parquet digests and the ordered five-grade label mapping. The 413 source training and 103 source test images are both external evaluation data. Pool them for the primary analysis and show both partitions separately. This is a transfer study outside the challenge ranking. The two partitions come from the same source.

Use the entire RGB frame resized to 224 × 224 with Lanczos and the existing ImageNet normalization. Use no test-time adaptation, image selection, cropping or tuning on this cohort. Check exact model-input RGB duplicates within IDRiD and against the APTOS manifest hashes. Halt on any exact match. Count perceptual hash candidates (Hamming distance ≤4) separately. A low distance alone cannot establish duplication. Patient identifiers are unavailable. Image checks cannot establish patient independence or exclude pretraining overlap.

## Locked comparisons

Replay all 86 configurations with their five existing heads. Confirm each head reproduces the prior validation metrics before external scoring. Fit no new grading heads or calibration parameters. The primary contrast is the previously selected DINOv3 CLS mixed cost-sensitive head versus the previous ResNet50 mixed CE reference. Also compare against ResNet50 mixed cost, DINOv3 CLS mixed CE and DINOv2 patch mean with width weighting (highest internal macro F1). The other configurations are descriptive. No reselection using IDRiD.

The primary endpoint is five-class argmax macro F1. Report grade MAE, quadratic kappa, AUROC for grade ≥2 and ≥3, average precision for ≥3, top-label ECE, Brier score and severe undercalls. For each head separately, lock each grade ≥2 and ≥3 probability cutoff to the highest-sensitivity strict decision allowing at most 5% false positives among the 560 internal validation images' negatives. Exclude all ties at the first disallowed score. Save these cutoffs before external evaluation. Report sensitivity and achieved specificity on IDRiD without moving the thresholds. Internal threshold fitting statistics are descriptive. They differ from the prior cross-fitted analysis.

Use 1,000 paired image bootstrap draws stratified by source partition and grade (seed 10). Use the same draws for all five heads and all prespecified contrasts. Average metrics over seeds within each draw, then report percentile 95% intervals for differences. These intervals condition on the observed grade mix and fitted models. They omit refitting, unknown patient clustering, selection and multiplicity. Grade proportions affect average precision and other metrics. Differences between cohorts do not identify a causal camera effect. Report validation evidence only.
