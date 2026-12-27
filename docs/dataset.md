## Dataset Summary

- Total images: 3,662
- Classes: 5
- Resolution: 224×224
- Format: PNG
- RGB images
- Class imbalance observed:
  - No_DR: 1,805
  - Mild: 370
  - Moderate: 999
  - Severe: 193
  - Proliferate_DR: 295
- Blur score distribution analyzed
- Brightness distribution analyzed
- No corrupted files

## APTOS duplicate audit

SHA-256 of the decoded 224 × 224 RGB pixels identified 3,534 distinct images across 3,662 rows. The 123 repeated groups contain 251 rows. Of those groups, 30 contain conflicting grades (62 rows). The [audit table](../reports/data_audit/duplicates.csv) retains all copies and original grades. Its conflict flag covers whole reviewed groups, including near matches.

The historical seed-10 split placed 58 exact groups in more than one partition. Of these, 30 crossed train and test, including six groups with inconsistent grades. This affected 31 of 733 test rows. Replaying the original ResNet50 with the historical training statistics reproduced accuracy 0.841746 and macro F1 0.697742. These figures describe the original experiment only.

## Grouped v2 (current)

The [manifest](../data/processed/diabetic_retinopathy/image_metadata.csv) retains all 3,662 records. Use **only rows with `role == "primary"`** for training, normalization, calibration and evaluation. The dataset factory enforces this selection. For compatible groups the lowest image ID is the representative. The other 97 records have role `redundant` and keep their original partition for traceability.

| Partition | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Active rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1149 | 214 | 589 | 107 | 170 | 2229 |
| Validation | 287 | 56 | 148 | 27 | 42 | 560 |
| Test | 360 | 68 | 184 | 33 | 52 | 697 |
| Total | 1796 | 338 | 921 | 167 | 264 | 3486 |

### Pair review

The v1 screen produced 139 candidates. The [second pass](../reports/data_audit/near_pair_review.csv) compares green-channel detail after masking the field boundary, checks SIFT correspondences with RANSAC and measures mean absolute RGB differences. The 12 likely matches have masked similarity of at least 0.9839 and 187–592 geometric inliers. The other 127 have masked similarity at most 0.301 and at most five direct inliers. The thresholds in `review_pairs.py` are audit heuristics. The original 139 decisions can be inspected in the [local image viewer](../reports/data_audit/near_pair_review.html).

Only the 12 likely same-photo links and exact RGB copies are joined transitively. This produces 3,523 groups. V2 preserves the original v1 partition of each retained record. No retained group or digest crosses partitions. This does not establish patient independence or exclude every possible near match.

### Conflicting source labels

All 79 rows from 37 groups with conflicting grades have `role = review` and `split = review`. Their grades agree with the local source CSV. The conflicts occur in the source itself. There are 29 exact-only, six near-only and two mixed groups. Counting only representative pairs misses aliases, and counting each pair as a separate case overcounts groups with three files.

- [Group queue](../reports/data_audit/label_conflicts.csv) and [local image viewer](../reports/data_audit/label_conflicts.html) put six groups spanning the project's grade-2 referral threshold first. Five contain grades 1 and 2. One contains grades 1 and 4 on identical files. Ten groups span at least two grades.
- [All 47 within-group comparisons](../reports/data_audit/conflict_pairs.csv) include 43 pairs with different grades. Of these, 32 are byte-identical and 11 have small pixel differences.
- Keep every case pending independent adjudication from source records or qualified graders. Duplicate counts and model outputs cannot settle the correct grade. Preserve original labels and record any adjudication separately before issuing a new manifest version.

These exclusions change the test population. Report them alongside new scores. Results from this subset cannot be directly compared to the historical 733-image benchmark.

## Grouped v1 (archived)

1. Validate IDs and grades against `train.csv`. Hash RGB pixels and compute a 64-bit perceptual hash from the median-thresholded low-frequency 8 × 8 DCT of a 32 × 32 grayscale image.
2. Compare representatives of distinct pixel hashes. For the 2,306 pairs within Hamming distance 4, compare high-frequency green-channel detail in the central 144 × 144 crop. Subtract a Gaussian blur of radius 3 and link pairs with cosine similarity at least 0.5. The [pair list](../reports/data_audit/near_pairs.csv) marks 139 candidates. The `linked` field reports the v2 decision. These thresholds are heuristics for grouping. Links can miss genuine matches or combine different eyes.
3. Keep each connected component together, including exact copies. The largest component contains 45 rows. Sort by image ID and use the first fold of shuffled five-fold StratifiedGroupKFold twice with seed 10, first for test, then for validation within the remainder. The [manifest](../data/processed/diabetic_retinopathy/image_metadata.csv) fixes the resulting assignments across library versions. Only regenerate it deliberately with the pinned dependencies.
4. Check that each RGB digest and group occurs in only one partition. The v1 split has zero detected cross-partition groups. Patient-level independence remains unverified because the metadata lacks patient IDs.

| Partition | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Rows | Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1156 | 236 | 639 | 123 | 189 | 2343 | 2213 |
| Validation | 288 | 60 | 160 | 31 | 47 | 586 | 551 |
| Test | 361 | 74 | 200 | 39 | 59 | 733 | 662 |

## Reproduction

From the project root, install the training dependencies and provide the raw images, `train.csv`, tracked manifest and audit CSVs. The frozen v1 and historical assignments are retained. To rerun the image comparisons and rebuild v2, use

```bash
python -m modules.diabetic_retinopathy.preprocessing.review_pairs
python -m modules.diabetic_retinopathy.preprocessing.prepare_data
```

The first command recomputes the reviewed CSV for the 139 candidates. Review any changed verdicts before the second command. The second verifies source IDs, labels, pixel digests and candidate groups, then rebuilds active roles and audit tables. The HTML viewers are snapshots of this review and reference local PNGs. The loader verifies each image digest when accessed.

New training uses `split` and `role`, computes RGB mean and standard deviation on training images only and saves them with input size, preprocessing version, model name and a split fingerprint in both checkpoints. Evaluation and calibration verify that fingerprint. Inference and Grad-CAM use the same deterministic transform. V1 weights are replayed only if the original fingerprint matches `v1_group_id` and `v1_split`. Historical weights without metadata use the original training statistics and `legacy_split` for replay. Keep those results separate from grouped runs.

Train the grouped ResNet50 from ImageNet weights. Select the checkpoint on validation macro F1, fit a fresh temperature on validation data and report test results separately. See the [run commands](../README.md#3-training). The grouped run has no full benchmark yet.
