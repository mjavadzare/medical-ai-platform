# Does framing predict the APTOS label?

**Yes, in this sample.** An 8×8 outline alone ranked grades 2–4 above grades 0–1 with 0.929 out-of-fold AUROC. The historical ResNet50 also responded to exterior changes on a subset of images. These are exploratory findings about [Grouped v2](dataset.md). Both experiments use only primary training images. The 560 validation and 697 test images remain reserved.

![Label association and sensitivity to background fill](../reports/shortcut_audit/summary.png)

## 1. How much information does the outline carry?

We used 2,229 distinct training groups, including 866 records with grade ≥2. Each random forest has 150 trees and a minimum of five samples per leaf. We pooled predictions from five stratified folds, each predicted by a forest fitted on the other four folds. Seed 10 controls shuffling and fitting.

| Input | Pooled AUROC |
| --- | ---: |
| Filled outline, red > 10 | 0.9282 |
| Filled outline, red > 25 | 0.9287 |
| Filled outline, red > 40 | 0.9216 |
| Bounding rectangle, red > 25 | 0.8736 |
| Rectangle width alone | 0.8706 |
| Metadata brightness and blur | 0.7380 |
| Outline at 25, mean of 10 label permutations | 0.4935 |

For each threshold, fill the largest external contour and average it over an 8×8 grid. The resulting 64 fractions retain the shape and position of the field. Interior texture and holes are removed. The outline can still depend on exposure and peripheral intensity. Brightness and blur are a separate comparison computed from the metadata.

For threshold 25 the five fold AUROCs range from 0.908 to 0.947. A 95% bootstrap interval of 0.918–0.938 uses 1,000 stratified resamples of the fixed scores. It excludes uncertainty from refitting and unknown patient clustering. The ten shuffled runs span 0.467–0.532 and serve as a sanity check.

**The association varies with case mix.** In the 150–159 pixel width bin, only 16 of 334 rows have grades 2–4. In the 180–189 bin, 330 of 363 do. Restricting the same out-of-fold outline scores to grades 1–4 lowers AUROC to 0.718 (1,080 records). For grades 1 and 2 alone it is 0.741 (803 records). Neither slice was refitted.

[Fold scores, width counts and controls](../reports/shortcut_audit/frame_probe.json)

## 2. What happens when only the exterior changes?

The frozen [Experiment 07](experiment-07.md) ResNet50 used its original training normalization and temperature 0.9196. We selected 442 v2 primary training records whose **entire reviewed group** belonged to the historical test partition. This excludes known copies in the historical training or validation data. The checkpoint digest is verified before scoring. This is a retrospective diagnostic on the old model. A new v2 model will need a separate evaluation.

A pixel qualifies if it is outside the filled red > 10 contour, all RGB values are ≤5, and no channel exceeds 10 in its 11×11 neighborhood. We keep only four-connected regions touching the image edge. This conservative rule reduces the chance of changing retinal content but is still a heuristic. It leaves the field geometry fixed. Across 442 images the median eligible area was 12.1%. The 24 images with no eligible pixels served as unchanged controls and passed the probability equality check within numerical tolerance.

We set all three channels in the eligible region to a constant on a fresh copy for each condition. Gray 0 also changes near-black pixels. The same 418 eligible images form every row below.

| Fill (0–255) | Grade changed | Flag off → on | Flag on → off | Mean absolute change in P(grade ≥2) | Change ≥10 percentage points |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 | 2 | 1 | 0.33 pp | 0 |
| 8 | 9 | 0 | 2 | 0.74 pp | 3 |
| 32 | 10 | 0 | 2 | 1.20 pp | 8 |
| 96 | 13 | 4 | 1 | 1.18 pp | 11 |

The flag is the API's `referable_dr` field, set when the most probable grade is ≥2. The probability column sums probabilities of grades 2, 3 and 4. The full triage policy also uses confidence and entropy. Changes in the flag do not necessarily change the final triage status. Each row compares with the original. An image may change across multiple rows.

**Ranking can hide individual changes.** On all 442 images, the summed score had AUROC 0.9883 on originals and 0.9876 with gray 96. At that fill, 13 of 418 eligible grades changed (3.1%) and five flags changed (1.2%). These shifts do not identify which prediction was correct.

In a separate destructive control, the input was the full-resolution outline at threshold 25, filled with uniform RGB (105, 56, 19) on black. The same frozen model reached AUROC 0.7695 on these synthetic inputs. This shows a label association in its responses even without texture. The input is artificial, so the score cannot quantify how much of the original performance comes from geometry. The probe and the ResNet50 use different samples, tasks during training and input resolutions.

[Checkpoint fingerprint, paired metrics and controls](../reports/shortcut_audit/frame_sensitivity.json)

## Reproduce locally

Run from the repository root with the training requirements, the tracked manifest and local raw PNGs in place. The sensitivity run also requires the original Experiment 07 best checkpoint under `modules/diabetic_retinopathy/artifacts/checkpoints/`. Pass `--checkpoint PATH` for a relocated copy. Each audit accepts `--output PATH`. The chart reads the default reports and can be rebuilt without images or weights.

```bash
python -m modules.diabetic_retinopathy.evaluation.frame_probe
python -m modules.diabetic_retinopathy.evaluation.frame_sensitivity
python -m modules.diabetic_retinopathy.evaluation.plot_shortcut_audit
python -m pytest -q tests/test_frame_probe.py tests/test_frame_sensitivity.py
```

## Next experiment

Compare an unchanged v2 baseline with conservative background augmentation under identical seeds and training budgets. Use training folds for development, then check per-width performance, grade flips, macro F1 and calibration on validation. Preserve peripheral pixels. Freeze the choice before testing, then evaluate on a second acquisition source. Field width is a proxy and cannot identify the camera, the patient or the cause of the association.
