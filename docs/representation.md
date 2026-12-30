# Frozen features, site separation and grade-zero transfer

**Both encoders retained information about grade zero on EyePACS and ODIR.** A locally fitted linear classifier reached AUROC 0.764 and 0.770 respectively on frozen DINOv3 features. The advantage over training on DeepDRiD shrank on EyePACS when both training sets were limited to 150 patients. On Tianjin the direction changed under stricter screening. Even among grade-zero patients alone, a classifier could identify the source dataset almost perfectly.

Effective rank remained similar across cohorts. These tests found strong distribution shift with no clear evidence of a global collapse in feature diversity. They cannot exclude loss of features that matter for specific grades.

[Protocol frozen before scoring](representation-protocol.md) · [Protocol commit](https://github.com/mjavadzare/medical-ai-platform/commit/9f1afcb) · [Fold results](../reports/representation/probes.json) · [Geometry and site tests](../reports/representation/geometry.json) · [Tianjin follow-up](../reports/representation/sensitivity.json)

## Can a linear classifier recover the labels?

We used the higher eye grade as the patient reference and averaged the two eye embeddings for each field. Grade zero is the positive class. Source classifiers used 200 DeepDRiD training patients, one model per field. We averaged their decision scores on each external patient. On 100 DeepDRiD validation patients the mean of the two corresponding field AUROCs was 0.970 for Atto and 0.966 for DINOv3.

For local training we fit the same balanced logistic regression using only the training portion of each site fold. The source and local columns average AUROCs across the same five held-out patient folds. The old head column is the [earlier standalone score](grade-zero.md) using the log ratio of zero to the largest competing probability, averaged across five seeds on each full screen. It is a descriptive benchmark. The [prior centroid score](../reports/grade_zero/shift.json) used the direction between source class means.

| Cohort | Encoder | Old head | Source centroid | Source linear | Local linear | Local minus source (95% interval) |
|---|---|---:|---:|---:|---:|---:|
| EyePACS | Atto | 0.649 | 0.586 | 0.621 | 0.719 | +0.098 (+0.072 to +0.124) |
| EyePACS | DINOv3 | 0.652 | 0.638 | 0.673 | 0.764 | +0.092 (+0.068 to +0.115) |
| Tianjin | Atto | 0.588 | 0.550 | 0.594 | 0.622 | +0.028 (−0.037 to +0.097) |
| Tianjin | DINOv3 | 0.556 | 0.541 | 0.554 | 0.681 | +0.127 (+0.050 to +0.198) |
| ODIR | Atto | 0.651 | 0.645 | 0.620 | 0.755 | +0.135 (+0.107 to +0.165) |
| ODIR | DINOv3 | 0.641 | 0.605 | 0.616 | 0.770 | +0.154 (+0.121 to +0.186) |

![Paired change in AUROC for local training on main and stricter samples](../reports/representation/gaps.png)

Local training uses labeled target patients and is an exploratory diagnostic. It gives no estimate for a new site without labels. AUROC measures ranking and cannot establish performance at any clinical threshold. The task is binary and does not assess full five-grade recovery.

We standardized each feature using only training patients, used L2 regularization with C = 0.01 and stratified the five folds by zero status using seed 42. We resampled patients 2,000 times within fold and grade, sharing draws between classifiers. The paired percentile intervals condition on the fixed scores and partitions. They omit training variability. Shuffling training labels yielded main-site AUROCs of 0.470–0.523. Additional split seeds are reported in the fold results. No multiple comparison correction was applied.

## What changes at equal labeling budgets?

The full local models used about 1,830, 400 and 1,188 training patients per fold respectively. For this control we drew 50 zeros and 100 nonzeros without replacement from each training pool, repeated five times per fold, and used the same test patients. Source field models shared the same 150 patient IDs. Counts within nonzero grades still vary.

| Site | Atto source | Atto local | DINOv3 source | DINOv3 local |
|---|---:|---:|---:|---:|
| EyePACS | 0.618 | 0.632 | 0.668 | 0.676 |
| Tianjin | 0.586 | 0.606 | 0.556 | 0.639 |
| ODIR | 0.623 | 0.684 | 0.612 | 0.702 |

On EyePACS the DINOv3 gap dropped from 0.092 to about 0.008. More labeled data may account for much of the primary gain there. ODIR retained a gap of about 0.090 at equal counts. The balanced-budget comparison changes both sample size and label mix. These are descriptive results.

## Why Tianjin needs separate treatment

The main samples contain 2,288 EyePACS, 500 Tianjin and 1,485 ODIR patients. The stricter overlap screens retain 1,216, 108 and 1,086 respectively. These subsets overlap the main analyses.

| Strict screen | Atto source → local | DINOv3 source → local |
|---|---:|---:|
| EyePACS | 0.608 → 0.709 | 0.668 → 0.751 |
| Tianjin | 0.620 → 0.450 | 0.474 → 0.277 |
| ODIR | 0.629 → 0.750 | 0.627 → 0.773 |

Strict Tianjin has 87 zeros and just 21 nonzeros, including one severe case. The local DINOv3 result remained below chance across the five additional splits (0.294–0.349). We retained the original score orientation. Main Tianjin also showed split sensitivity, with local DINOv3 AUROC 0.601–0.669 across the additional seeds.

After observing this reversal, we drew 100 subsets of the main Tianjin cohort matching the strict grade counts (87, 6, 14, 1, 0). For each subset we repeated the local five-fold probe. Median AUROCs were 0.584 for Atto and 0.580 for DINOv3. Thirteen Atto draws and zero DINOv3 draws were at or below the observed strict result. This post hoc check uses overlapping subsets. It cannot isolate the effect of screening or serve as a formal significance test. Patient selection, acquisition, label reliability and small-sample variability remain open questions.

## Can the site be recognized among grade-zero patients?

We compared 50 DeepDRiD patients with 50 external patients, all grade zero, in ten samples per source field. Each score averages held-out five-fold AUROCs. Shuffled training-site labels provide the control. For the distance metrics we took 25 source zeros and compared them with 25 disjoint source zeros or 25 target zeros over 20 draws. Features for distances were standardized on DeepDRiD training patients only.

| Target | Encoder | Site AUROC | Shuffle | MMD² | CORAL |
|---|---|---:|---:|---:|---:|
| EyePACS | Atto | 0.9992 | 0.5153 | 0.2321 | 0.0441 |
| EyePACS | DINOv3 | 0.9997 | 0.5122 | 0.2122 | 0.0319 |
| Tianjin | Atto | 0.9999 | 0.4793 | 0.3269 | 0.0288 |
| Tianjin | DINOv3 | 1.0000 | 0.4762 | 0.3256 | 0.0218 |
| ODIR | Atto | 0.9926 | 0.5049 | 0.1538 | 0.0311 |
| ODIR | DINOv3 | 0.9991 | 0.4885 | 0.1374 | 0.0259 |

Within-source MMD² was −0.0021 for Atto and −0.0016 for DINOv3. The unbiased estimate can be slightly negative in finite samples. The RBF kernel used the median squared distance between distinct source zeros as squared bandwidth. Within-source CORAL was 0.0124 and 0.0165 respectively. CORAL measures the squared Frobenius covariance difference divided by four times squared feature width. Interpret distances relative to each encoder's baseline. Dataset recognition alone cannot establish that a particular shortcut drives grading.

## Effective rank and alignment

We centered raw features and averaged ten samples of 100 patients per cohort. DeepDRiD results average fields. Validation has exactly 100 patients, so draws reuse the same people. Effective rank is the exponential entropy of normalized singular values, with a maximum of 99 after centering. PC1 is the variance fraction in the leading component. Linear centered kernel alignment (CKA) uses U-centered Gram matrices for the same patient rows in both encoders. Shuffling patient correspondence supplies the control.

| Cohort | Atto rank | Atto PC1 | DINOv3 rank | DINOv3 PC1 | CKA | Shuffled CKA |
|---|---:|---:|---:|---:|---:|---:|
| DeepDRiD train | 63.49 | 20.3% | 70.73 | 17.1% | 0.660 | 0.013 |
| DeepDRiD validation | 62.94 | 22.1% | 70.91 | 17.4% | 0.595 | 0.001 |
| EyePACS | 62.74 | 23.5% | 69.64 | 16.4% | 0.580 | −0.006 |
| Tianjin | 61.25 | 23.5% | 68.59 | 21.3% | 0.610 | 0.001 |
| ODIR | 65.50 | 21.2% | 71.40 | 14.6% | 0.547 | 0.004 |

The encoders share some within-cohort structure. These CKA values do not compare unrelated patients across datasets or establish that the shared structure encodes severity.

## UMAP

![Two projections colored by cohort and grade](../reports/representation/umap.png)

Each row shows one unsupervised projection colored twice. Each encoder used 200 patients per main dataset including DeepDRiD training field one. The pooled standardization applies only to this display. The site colors cluster more visibly than the grade colors. Distances across plots have no common scale. ODIR grades are [keyword-derived proxies](dro-defer.md#new-external-data). No individual coordinates or features are included.

## Reproduce

Complete the [grade-zero setup](grade-zero.md#scope-and-reproduction). Use the optional requirements file for UMAP. The numerical probes use the existing training environment. The sensitivity command reproduces the exploratory Tianjin follow-up.

```bash
python -m pip install -r requirements-representation.txt
python -m modules.diabetic_retinopathy.evaluation.representation_probes
python -m modules.diabetic_retinopathy.evaluation.representation_geometry
python -m modules.diabetic_retinopathy.evaluation.representation_sensitivity
python -m modules.diabetic_retinopathy.evaluation.plot_representation
python -m modules.diabetic_retinopathy.evaluation.plot_representation_gaps
python -m pytest -q
```

All cohorts have informed research. No inference model, referral queue or reserved APTOS outcome was changed.
