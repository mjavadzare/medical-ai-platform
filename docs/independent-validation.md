# Independent external validation on DeepDRiD

**The learned router reduced weighted cost in all five seeds on a cohort new to this project.** At 80 referrals out of 400 images, cost per image fell from 1.0110 with low-confidence referral to 0.9255 with learned referral. The primary paired difference was **−0.0855** (95% patient bootstrap interval **−0.1320 to −0.0380**). The simpler direct severity rule achieved 0.8845 and fewer severe undercalls, with slightly more overall grade errors than the learned router.

[Locked protocol](independent-protocol.md) · [Overlap audit](../reports/independent/audit.json) · [Per-seed results](../reports/independent/runs.csv) · [All means and intervals](../reports/independent/comparison.json) · [Earlier study](severity-defer.md)

![Paired cost changes for learned versus confidence referral and direct severity versus learned referral across cohorts](../reports/independent/comparison.png)

## What was independent?

We used the complete labeled regular-fundus validation split from the [DeepDRiD challenge team](https://github.com/deepdrdoc/DeepDRiD/tree/56d8af71319803150d0e7b90533e0918c7bf85ee/regular_fundus_images/regular-fundus-validation). This split had no role in the project's training, calibration or policy selection. The provider calls it validation. We used it once as an external evaluation cohort. The [protocol commit](https://github.com/mjavadzare/medical-ai-platform/commit/4b392e2) predates scoring. We replayed all 588 development rows from commit 8a132e9 before evaluating frozen models. We used the same encoders, checkpoints, routers, seeds, cost weights and APTOS thresholds throughout.

Each of 100 patients contributed two views per eye. Both views use that eye's grade. The 400 images include 174 grade 0, 46 grade 1, 92 grade 2, 68 grade 3 and 20 grade 4. Thirty patients had at least one eye graded 3 or 4. No quality exclusion was applied.

The audit compared RGB and perceptual hashes against 4,838 prior rows including the APTOS manifest, all IDRiD rows, Messidor-2 and both DDR samples. No cross-cohort matches were detected. No exact duplicates were detected within DeepDRiD. The 33 internal perceptual candidates involved 37 patients. A hash distance of at most four is a screening heuristic. Cross-source patient identity and exposure during foundation model pretraining remain unknown.

## How to read the results

The ConvNeXt Atto student grades every image. The DINOv3 ensemble replaces the 80 referred predictions. We count the resulting system's errors, including teacher mistakes. The primary router uses the student probabilities to estimate the reduction in cost from handing off each image. The direct rule adds four times the probability of grades 3–4 to low confidence when the student's predicted grade is below 3. All rule comparisons use the same soft KD student except the earlier alternative student objectives.

A severe undercall is a true grade 3 or 4 predicted below 3. It costs five units. Other wrong grades cost one and correct grades cost zero. These weights are experimental. Cost equals (wrong grades + 4 × undercalls) / 400. The weight in each learned policy's name controls its routing decision. All rows are evaluated at weight five.

The table gives averages across five matched seeds, with a single ensemble as teacher. Undercalls count images among the 88 severe views. Affected patients count people with at least one undercall among 30 with severe disease grades. F1 is macro-averaged and QWK is quadratic weighted kappa. Standalone rows use no routing.

| Policy | Grade error | Undercalls | Affected patients | F1 | QWK | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Soft KD alone | 51.80% | 51.0 | 25.8 | 0.2902 | 0.4986 | 1.0280 |
| Teacher alone | 53.50% | 44.0 | 22.0 | 0.2894 | 0.5353 | 0.9750 |
| Hard labels | 51.55% | 55.2 | 27.0 | 0.2605 | 0.4861 | 1.0675 |
| Ordinal + features | 52.75% | 48.2 | 24.0 | 0.2891 | 0.5046 | 1.0095 |
| Original uncertainty | 53.10% | 50.0 | 24.6 | 0.2677 | 0.4825 | 1.0310 |
| OOF uncertainty | 52.60% | 50.2 | 24.0 | 0.2704 | 0.4869 | 1.0280 |
| OOF grades | 52.35% | 49.2 | 24.4 | 0.2786 | 0.5032 | 1.0155 |
| Both OOF | 52.40% | 48.8 | 24.0 | 0.2775 | 0.4941 | 1.0120 |
| OOF soft KD | 52.20% | 49.4 | 24.4 | 0.2947 | 0.5143 | 1.0160 |
| Soft KD confidence | 52.50% | 48.6 | 24.2 | 0.2898 | 0.5088 | 1.0110 |
| Learned student error | 52.45% | 53.6 | 25.0 | 0.2695 | 0.4846 | 1.0605 |
| Learned student cost | 51.95% | 46.2 | 22.8 | 0.2928 | 0.4968 | 0.9815 |
| Learned error reduction | 51.80% | 56.6 | 26.6 | 0.2701 | 0.4902 | 1.0840 |
| Learned reduction, weight 2 | 51.50% | 48.6 | 23.4 | 0.2850 | 0.4972 | 1.0010 |
| Learned reduction, weight 5 | 50.55% | 42.0 | 21.2 | 0.3071 | 0.5059 | 0.9255 |
| Learned reduction, weight 10 | 50.85% | 39.0 | 20.8 | 0.3044 | 0.5194 | 0.8985 |
| Direct severity score | 51.25% | 37.2 | 20.4 | 0.3080 | 0.5428 | 0.8845 |

- **Why the learned policy helped.** Confidence referral corrected 10.2 wrong grades and introduced 13.0 new errors on average. Learned referral corrected 13.4 and introduced 8.4. It reduced undercalls from 48.6 to 42.0 and affected patients from 24.2 to 21.2.
- **Tradeoff with the direct rule.** Direct referral produced 37.2 undercalls and 205.0 wrong grades versus 42.0 and 202.2 with learned referral. Its cost difference versus confidence was −0.1265 (−0.1755 to −0.0760). Versus learned referral the difference was −0.0410 (−0.0880 to −0.0015). Both are secondary contrasts without adjustment for multiple comparisons. Even the lowest observed overall grade error was 50.55%.
- **Similarity sensitivity.** Removing every patient with a perceptual candidate left 252 images from 63 people, including 20 with severe grades. At 51 referrals, the primary difference remained negative at −0.0786 (−0.1286 to −0.0262). This subset overlaps the main sample.
- **Transferring thresholds.** The primary analysis ranks a whole batch. Applying the original thresholds calibrated on 280 APTOS images instead referred an average 127.0 images for confidence, 44.6 for learned routing and 86.0 for the direct rule. Costs were 0.9985, 0.9290 and 0.8845 respectively. The nominal APTOS workload did not transfer reliably.

## Comparison with the earlier study

| Cohort | Confidence cost | Learned cost | Direct cost | Learned minus confidence, 95% interval |
|---|---:|---:|---:|---:|
| Messidor-2, development | 0.4130 | 0.3769 | 0.3676 | −0.0361 [−0.0852, +0.0028] |
| DDR, development | 1.5916 | 1.4195 | 1.3535 | −0.1721 [−0.2949, −0.0809] |
| DeepDRiD, external | 1.0110 | 0.9255 | 0.8845 | −0.0855 [−0.1320, −0.0380] |

Interpret differences within cohorts because case mix and sampling differ. The earlier intervals resampled images. Here 2,000 paired draws resampled whole patients with replacement, carrying all four views together. Each draw repeated ranking and averaged matched differences over seeds. The interval conditions on fitted models. Referrals are still made per image. The fallback is another model and human reviewer performance is unknown. The remaining error burden rules out a clinical readiness claim. No serving changes were made. The 697 APTOS test images remain reserved.

## Reproduce

Complete the [previous setup](severity-defer.md#limits-and-reproduction), including local historical images, caches and model weights. Use the [DeepDRiD provider's data terms](https://github.com/deepdrdoc/DeepDRiD). The downloader verifies the label table and each Git blob. Images are converted to RGB and resized to 224 × 224 with Lanczos. Only aggregate results are published. Reproduction uses exact historical outputs and feature fingerprints, so changes in software or numerical backends may trigger a mismatch.

```bash
python -m modules.diabetic_retinopathy.evaluation.deepdrid_download
python -m modules.diabetic_retinopathy.evaluation.deepdrid
python -m modules.diabetic_retinopathy.evaluation.validate_independent
python -m modules.diabetic_retinopathy.evaluation.plot_independent
python -m pytest -q
```

The plot requires only the published aggregate JSON files. Credit to the DeepDRiD team for the regular fundus data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [previous data sources](multisource.md#data-and-controls) for the reference cohorts.
