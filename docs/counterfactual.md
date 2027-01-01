# Counterfactual lesion-preserving learning

**Keep constrained referral as the research reference and simple fusion as the active comparator.** The consistency loss stabilized lesion probabilities under simulated acquisition changes on IDRiD. Ordinary augmentation performed better on the combined shift. Neither the patient decisions nor the external stability tests support replacing the existing model with the consistency specialist.

[Protocol](counterfactual-protocol.md) · [Pair audit](../reports/counterfactual/views.json) · [Source training](../reports/counterfactual/training.json) · [Patient results](../reports/counterfactual/comparison.json) · [1,230 aggregate runs](../reports/counterfactual/runs.csv)

![Paired lesion and patient stability under a compound shift](../reports/counterfactual/comparison.png)

## Patient decisions at fixed referral capacity

The prespecified policy uses the original constrained queue, with 458 of 2,288 EyePACS patients, 100 of 500 Tianjin patients and 297 of 1,485 ODIR patients referred to DINOv3. The specialist may raise a low grade only when both graders assign a grade below 3. Source selection retained the unchanged queue for both guarded models. At 0.50 the consistency model reduced training misses from 14.22% to 14.06%, but raised historical cost from 0.534 to 0.537. No feasible threshold improved the source miss rate. The primary comparison with constrained referral is therefore exactly zero by construction.

The table shows **misses among severe patients / overcalls among non-severe patients** in percent on the original development screens. Lower values are preferable. All 29 historical methods were replayed on the same patients across five seeds. The 0.35 rows are a supplemental analysis registered after source selection and before target scoring. They apply the [clean fusion cutoff](explicit-lesions.md) without changing the queue.

| System | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Constrained and selected consistency policy | 18.51 / 21.73 | 57.14 / 7.30 | 26.59 / 13.53 |
| Weak complementary specialist | 17.52 / 23.41 | 57.14 / 14.69 | 25.85 / 14.38 |
| Artifact-adjusted fusion | 16.69 / 22.57 | 57.14 / 7.38 | 21.22 / 18.28 |
| Clean fusion at 0.35 | 16.53 / 22.46 | 57.14 / 7.59 | 22.20 / 15.00 |
| Ordinary augmentation, selected 0.40 | 17.36 / 22.29 | 57.14 / 7.83 | 23.17 / 14.58 |
| Ordinary augmentation at 0.35 | 17.02 / 22.50 | 57.14 / 8.07 | 22.20 / 15.12 |
| Contrast guard at 0.35 | 16.86 / 22.46 | 57.14 / 7.67 | 21.22 / 15.15 |
| Guard and consistency at 0.35 | 16.69 / 22.63 | 57.14 / 7.83 | 22.20 / 15.20 |
| Guard and consistency at 0.50 | 17.85 / 22.01 | 57.14 / 7.38 | 24.39 / 14.01 |
| Consistency on miss-risk queue, selected 0.40 | 16.20 / 24.64 | 57.14 / 8.80 | 19.02 / 16.62 |

Compared with clean fusion at 0.35, consistency changed misses by +0.17 points on EyePACS [−0.33, +0.66], 0.00 on Tianjin [0.00, 0.00] and 0.00 on ODIR [−0.73, +0.49]. Overcalls rose by 0.17, 0.24 and 0.20 points respectively. The three strict subsets also showed no clear improvement. Changing to the miss-risk queue reduced ODIR misses to 19.02% while overcalls increased by 3.09 points over constrained referral, exceeding the two-point allowance.

## Where consistency helped

From the original screened IDRiD photographs, generate registered versions at 512 pixels. Change exposure (0.72 gain and +5 offset), color (RGB gains 1.15, 0.88, 0.76), Gaussian blur (sigma 1.15) or JPEG quality (45). Keep each mask at its registered coordinates. In each annotated class, measure green-channel deviation from a 13-pixel local mean. Require at least 90% of the baseline absolute contrast mass to retain its sign and at least 70% of its magnitude. Try whole-image blend fractions of 1, 0.5, 0.25, 0.125 and 0. No mask-shaped area is pasted into a training image.

All 52 training color variants passed at full strength. Blur required a quarter-strength blend throughout. Exposure passed at half strength on 49 images and quarter strength on three. JPEG passed at quarter strength on 44 and one-eighth on eight. The guard changes the distribution of training strengths. It cannot guarantee that every lesion remains visible, especially tiny lesions contributing little contrast mass.

Train three new regional U-Nets with the same initialization seeds and 60 updates as the original. Rotate through the four changes, averaging clean and changed occupancy losses. The third model adds four times the mean squared probability difference, balanced equally between positive and negative tile labels. Across the 26 held-out IDRiD images, evaluate every model under identical, full-strength changes. The unseen compound combines RGB gains of 0.81, 0.74 and 0.93 with offset 4, Gaussian sigma 0.85 and JPEG quality 60.

| Training | Clean macro AP | Compound macro AP | Compound positive tile drift |
|---|---:|---:|---:|
| Clean | 0.4613 | 0.4145 | 0.1846 |
| Ordinary augmentation | 0.4682 | 0.4411 | 0.0985 |
| Guard | 0.4710 | 0.4239 | 0.1591 |
| Guard and consistency | 0.4713 | 0.4320 | 0.1254 |

Macro AP averages regional average precision over four lesion classes. Drift averages the absolute probability change over annotated positive class-tile pairs. Tile labels measure occupancy, with no assessment of pixel boundaries. The stability improvement relative to clean training was about 32%. The ordinary augmentation control reduced drift further while also achieving higher compound AP.

## Did stability transfer to patient scores?

Sample 64 patients per main screen without replacement, keeping both eyes together. Recompute the local features under the compound change and hold the global DINOv3 embeddings fixed. These pairs isolate the local branch. The full-cohort decision comparison above uses original images. External lesion visibility is unknown.

| Site | Clean fusion drift | Consistency drift | Paired change [95% interval] |
|---|---:|---:|---:|
| EyePACS | 0.0272 | 0.0329 | +0.0057 [0.0018, 0.0099] |
| Tianjin | 0.0270 | 0.0267 | −0.0004 [−0.0021, 0.0015] |
| ODIR | 0.0309 | 0.0390 | +0.0081 [0.0038, 0.0128] |

Higher drift indicates less stable scores. Stability on individual lesion tiles did not carry through the fitted severity classifier. The change in severe AUROC on original images was −0.006, +0.012 and −0.003 respectively. All three intervals included zero.

The stability intervals resample patients after averaging paired absolute differences across seeds. Decision intervals use 2,000 grade-stratified paired patient bootstrap draws with queue reranking. Results condition on the fitted models, without adjustment for multiple comparisons. Strict screens overlap the main ones. Tianjin has seven severe patients and ODIR uses keyword proxies. These simulated shifts and previously studied cohorts cannot establish causality or clinical safety.

## Reproduce

Complete the [explicit mask setup](explicit-lesions.md#reproduce) including the ordered local tile checkpoints. No target labels enter fitting. The separate EyePACS validation cohorts and reserved APTOS test outcomes stay outside the analysis.

```bash
python -m modules.diabetic_retinopathy.training.counterfactual_data
python -m modules.diabetic_retinopathy.training.train_counterfactual
python -m modules.diabetic_retinopathy.evaluation.compare_counterfactual
python -m modules.diabetic_retinopathy.evaluation.plot_counterfactual
python -m pytest -q tests/test_counterfactual_data.py tests/test_train_counterfactual.py tests/test_compare_counterfactual.py tests/test_counterfactual_reports.py
```

Only aggregate reports and the plot are published. The plot and aggregate tests run without raw photographs.
