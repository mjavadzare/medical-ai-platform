# High-resolution specialist and complementary expert learning

**Keep the constrained queue as the research reference.** Adding the 512-pixel complementary specialist recovered some previously shared misses on EyePACS and ODIR. The upper endpoint of the paired miss interval reached zero at every site. Tianjin also exceeded the overcall allowance. None of the three sites met all criteria.

[Protocol](lesion-specialist-protocol.md) · [Image audit](../reports/lesion_specialist/regions.json) · [Thresholds](../reports/lesion_specialist/training.json) · [Results](../reports/lesion_specialist/comparison.json) · [Aggregate runs](../reports/lesion_specialist/runs.csv)

![Ranking changes and the number of shared misses reached and recovered by the primary policy](../reports/lesion_specialist/comparison.png)

## Results at the same 20% referral capacity

Each cell shows **severe miss rate / overcall rate** in percent. Lower is better for both. The first five rows replay prior methods. The primary comparison adds the specialist to constrained routing. The last two rows explore changing the queue or lowering the threshold. All rows average the same five seeds.

| Method | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Constrained | 18.51 / 21.73 | 57.14 / 7.30 | 26.59 / 13.53 |
| DRO | 18.18 / 23.42 | 57.14 / 8.15 | 25.37 / 14.64 |
| Miss-risk queue | 18.35 / 23.92 | 57.14 / 8.60 | 23.41 / 15.27 |
| Previous direct rescue | 15.70 / 24.32 | 54.29 / 9.17 | 22.20 / 18.33 |
| Previous blend and rescue | 16.69 / 25.54 | 54.29 / 9.70 | 21.71 / 18.57 |
| Mean pooling, 512 | 17.69 / 24.26 | 57.14 / 14.16 | 25.12 / 14.41 |
| Attention, 224 | 16.53 / 25.04 | 57.14 / 19.51 | 25.37 / 14.34 |
| Attention, 512 | 17.52 / 24.84 | 57.14 / 12.78 | 26.59 / 14.30 |
| **Complementary attention, 512** | **17.52 / 23.41** | **57.14 / 14.69** | **25.85 / 14.38** |
| Complementary with miss-risk queue | 17.19 / 26.20 | 57.14 / 17.36 | 22.44 / 16.95 |
| Complementary at 0.50 | 16.20 / 25.34 | 57.14 / 19.88 | 24.63 / 15.82 |

### Where did the shared misses go?

Patients missed by both graders can only benefit from the primary specialist if the queue reaches them. Entries are mean patient counts per seed. A fractional count reflects different decisions on the same patients across runs.

| Site | Referred / patients | Both missed | Reached | Recovered | Added overcalls |
|---|---:|---:|---:|---:|---:|
| EyePACS | 458 / 2,288 | 21.6 | 10.8 | 1.2 | 36.6 |
| Tianjin | 100 / 500 | 4.0 | 0.0 | 0.0 | 36.4 |
| ODIR | 297 / 1,485 | 19.2 | 7.8 | 0.6 | 12.0 |

On Tianjin the primary queue missed all four opportunities. Even unrestricted review at 0.50 recovered none of them. It would have added 227.6 overcalls among patients graded below 3 by both models. Changing the queue alone cannot account for the transfer failure. On ODIR, the miss-risk queue with the new specialist reduced misses by 4.15 percentage points versus constrained [−7.07, −1.71], but increased overcalls by 3.42 points [2.78, 4.09]. Of the 3.4 recoveries, 2.6 were already available from that queue without the specialist.

### Primary paired differences

Differences are relative to constrained referral, with paired 95% intervals. Rates use percentage points. The last column shows average historical cost per patient. The specialist cannot introduce a new severe miss on an unchanged queue because it only raises low grades. Severe-to-zero counts were unchanged. The asymmetric cost increased at every main site.

| Site | Miss change | Overcall change | Cost before → after |
|---|---:|---:|---:|
| EyePACS | −0.99 [−2.31, 0.00] | +1.69 [1.38, 2.07] | 0.7781 → 0.7794 |
| Tianjin | 0.00 [0.00, 0.00] | +7.38 [6.13, 8.72] | 0.7624 → 0.8020 |
| ODIR | −0.73 [−1.71, 0.00] | +0.86 [0.58, 1.16] | 0.7902 → 0.7890 |

Under stricter duplicate screening the miss changes were −0.63, 0.00 and −0.33 points respectively. The strict Tianjin cohort contains only one severe patient. Four EyePACS photos had a short edge below 512 pixels and three had no usable tile at 512. They remained in the evaluation. An eye without usable tiles gets a very low specialist logit. All other main-screen images had a short edge of at least 512 pixels.

## Does resolution improve ranking?

The table compares severe AUROC across all patients before referral. The final column isolates the resolution change under identical attention training.

| Site | Mean 512 | Attention 224 | Attention 512 | Complementary 512 | 512 minus 224 [95% interval] |
|---|---:|---:|---:|---:|---:|
| EyePACS | 0.687 | 0.649 | 0.690 | 0.702 | +0.041 [0.014, 0.069] |
| Tianjin | 0.493 | 0.585 | 0.491 | 0.469 | −0.094 [−0.234, −0.002] |
| ODIR | 0.652 | 0.636 | 0.638 | 0.640 | +0.002 [−0.020, 0.023] |

The EyePACS gain shrank to +0.002 [−0.034, 0.044] in the strict subset. The interval for extra shared-error weighting included zero on all three main screens. The complementary model's AUROC among patients called low by both graders was 0.594, 0.187 and 0.604. These are the patients for whom the rescue decision matters. A useful next test would compare those scores against a specialist trained with actual lesion annotations and separate examples of acquisition artifacts.

## What the specialist learns

The [previous experiment](severe-rescue.md) showed that both Atto and DINOv3 missed most of the same severe patients. Changing which of those two models makes the decision has limited value in that situation. This study adds a separate classifier that reads local contrast at two spatial resolutions.

- Start with the original local photographs. Independently resize each to 224 and 512 pixels using Lanczos. Preserve the historical order of patients, eyes and fields. Rebuild the 224-pixel duplicate screen and check the archived grade arrays and strict masks. The strict screens overlap the main screens.
- Divide each eye into 64 regions. Use a red-channel field mask with erosion and discard regions with less than 25% usable area. Summarize color, green-channel variation and positive and negative green-channel contrasts at 7, 17 and 33 pixels. The 24 input features describe possible bright and dark structures, including vessels and artifacts. A learned pooling weight cannot identify a lesion reliably without separate localization evidence. There are no lesion masks in this experiment.
- A shared two-layer network maps each tile to 24 features. Average valid tiles or learn attention weights over them. Apply a linear readout per eye and take the larger logit as the patient score. Average eye and patient binary cross-entropy. In the complementary variant, multiply the training weight by four when both archived out-of-fold graders missed the severe patient in that field simulation. The specialist learns from the pixels and labels, with no expert predictions as inputs.
- Each of 200 training patients provides two bilateral simulations. Use patient folds for standardization and training, then refit on all training patients. Four variants, five seeds and five folds plus one refit yield 120 fits. Select one threshold per model and queue across the ten seed-field combinations. The original source routers were fitted on these patients and upstream folds overlap. This selection step does not measure generalization.

## How the decision changes

The primary system uses the archived constrained priority and sends the top 20% rounded up to DINOv3. A referred patient can receive a new severe grade only when both original graders predict below 3 and the local specialist score exceeds its source threshold. Choose grade 3 or 4 by the larger sum of the two original probabilities for that grade. Keep all other grades unchanged. The second queue uses estimated Atto miss risk, with its own source-selected thresholds.

The number of referred patients stays fixed. The specialist adds computation on top of DINOv3. We replay scores for all patients to measure ranking and access, but only referred decisions use specialist information. The unrestricted 0.50 diagnostic counts how many shared misses would be detected if every dual-low patient could be checked, alongside the corresponding additional false alarms. It has a different resource budget.

The historical cost counts an exact grading error once and adds four for a severe miss. An overcall is a final grade of 3 or 4 among patients with reference grades 0–2. Paired differences use 2,000 bootstrap draws of patients stratified by observed grade. Rerank each queue within each draw, keep seeds paired, then average across seeds. Percentile intervals condition on the fitted models and grade composition. There is no multiplicity adjustment. The three main screens have informed previous development. Tianjin has seven severe patients and ODIR labels are keyword-derived proxies. No independent clinical validation follows.

### Frozen source thresholds

Choose a threshold on out-of-fold source predictions by reducing severe misses subject to the cost and overcall constraints. The table shows the selected score cutoff for each queue. The same values apply across sites and seeds.

| Specialist | Constrained | Miss risk |
|---|---:|---:|
| Mean pooling, 512 | 0.50 | 0.55 |
| Attention, 224 | 0.50 | 0.55 |
| Attention, 512 | 0.55 | 0.60 |
| Complementary attention, 512 | 0.65 | 0.65 |

On the source, the primary policy reduced the severe miss rate from 14.22% to 13.28% and increased overcalls from 7.79% to 9.26%. These training estimates motivated the fixed 0.65 threshold. The reweighted specialist produces a score whose calibration on individual patients remains unverified.

## Reproduce

Complete the [rescue study](severe-rescue.md#reproduce) and retain the original local photos and earlier screening inputs. These commands use the prior development patients. The 385 severe patients, 692 workload patients and reserved APTOS test outcomes remain outside this experiment.

```bash
python -m modules.diabetic_retinopathy.training.lesion_regions
python -m modules.diabetic_retinopathy.training.train_lesion
python -m modules.diabetic_retinopathy.evaluation.compare_lesion
python -m modules.diabetic_retinopathy.evaluation.plot_lesion
python -m pytest -q tests/test_lesion_regions.py tests/test_lesion_mil.py tests/test_train_lesion.py tests/test_lesion_checkpoints.py tests/test_compare_lesion.py tests/test_lesion_reports.py
```

Ordered tile batches and seed checkpoints remain in the local processed-data directory. Rerunning the first two commands reuses compatible checkpoints and checks source membership. The plot and report tests require only aggregate files.
