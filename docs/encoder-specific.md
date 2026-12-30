# Do separate training schedules improve patient grading?

**We found no clear reduction in weighted cost versus shared geometry.** In the prespecified Tianjin comparison, cost fell from 0.8364 to 0.8176 per patient. The paired difference was −0.0188 (95% interval −0.0392 to +0.0016). Three of five seeds improved. EyePACS had identical mean cost under both schedules. Keep the existing models as research comparators.

![Paired differences in patient cost for EyePACS and Tianjin, with shared geometry as the primary reference](../reports/encoder_specific/comparison.png)

Both tables use the frozen patient-only referral rule, except for the last column which uses the [direct severity rule](robust-grading.md). Cost is the number of wrong grades plus four times the number of severe misses, divided by patient count. Lower is better. A miss is a true grade 3–4 predicted below 3. An overcall is the reverse. Counts are means across five matched runs. Grade-zero recall is the percentage of patients with reference grade 0 who received grade 0.

## Tianjin

The new evaluation includes 500 patients, 364 grade-zero cases, seven severe cases and 100 referrals to DINOv3.

| Training | Grade-zero recall | Wrong grade | Severe misses | Severe overcalls | Cost | Direct cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | 14.01% | 76.92% | 4.4 | 24.2 | 0.8044 | 0.7976 |
| Resolution | 14.78% | 78.48% | 4.6 | 18.0 | 0.8216 | 0.8012 |
| Geometry | 7.75% | 80.60% | 3.8 | 46.2 | 0.8364 | 0.8352 |
| Interpolation | 16.92% | 75.40% | 4.2 | 24.2 | 0.7876 | 0.7820 |
| Mixture | 11.32% | 79.48% | 4.4 | 29.2 | 0.8300 | 0.8164 |
| Mixture + consistency | 10.55% | 80.04% | 4.2 | 30.0 | 0.8340 | 0.8220 |
| Both frame-heavy | 9.62% | 80.16% | 4.2 | 29.6 | 0.8352 | 0.8248 |
| Both filter-heavy | 16.10% | 76.68% | 4.4 | 21.2 | 0.8020 | 0.7848 |
| Swapped | 11.37% | 78.96% | 4.6 | 20.6 | 0.8264 | 0.8104 |
| **Encoder-specific** | 14.18% | 78.40% | 4.2 | 30.4 | 0.8176 | 0.8068 |

Compared with shared geometry, encoder-specific training increased grade-zero recall by 6.43 percentage points (95% interval +4.72 to +8.35) and reduced severe overcalls by 15.8. Severe misses increased by 0.4 on average. With only seven severe patients this estimate is imprecise. Relative to the original training, the cost difference was +0.0132 (−0.0032 to +0.0304). Shared interpolation had the lowest observed patient-only cost among these ten conditions. This is a descriptive ranking.

Of 535 eligible pairs, none had an exact RGB match. We found 46 cross-source perceptual candidates (32 with APTOS, two with Messidor-2 and 12 with EyePACS), excluding 35 patients. The strict screen also excluded patients involved in any of 6,423 within-source perceptual candidates, leaving 108 patients with one severe case. Here the corresponding costs were 0.8296 for encoder-specific training, 0.8667 for geometry and 0.8222 for original training. Severe-case results in this subset carry little information.

## EyePACS

The development comparison includes 2,288 patients, 1,615 grade-zero cases, 121 severe cases and 458 referrals.

| Training | Grade-zero recall | Wrong grade | Severe misses | Severe overcalls | Cost | Direct cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | 10.86% | 81.11% | 42.0 | 256.6 | 0.8845 | 0.8928 |
| Resolution | 11.96% | 80.85% | 33.2 | 406.4 | 0.8665 | 0.8712 |
| Geometry | 18.18% | 76.14% | 41.0 | 291.4 | 0.8330 | 0.8410 |
| Interpolation | 11.55% | 80.83% | 42.8 | 261.6 | 0.8831 | 0.8929 |
| Mixture | 14.75% | 78.36% | 33.4 | 321.6 | 0.8420 | 0.8525 |
| Mixture + consistency | 14.70% | 78.23% | 33.4 | 327.4 | 0.8406 | 0.8498 |
| Both frame-heavy | 15.86% | 77.67% | 34.2 | 349.4 | 0.8365 | 0.8431 |
| Both filter-heavy | 12.09% | 80.51% | 36.0 | 349.8 | 0.8680 | 0.8710 |
| Swapped | 11.38% | 80.79% | 35.6 | 345.4 | 0.8701 | 0.8742 |
| **Encoder-specific** | 16.64% | 77.47% | 33.4 | 355.8 | 0.8330 | 0.8363 |

Compared with geometry, the new schedules missed 7.6 fewer severe patients on average but made 64.4 more severe overcalls. There were 30.4 additional wrong grades overall. At the predefined penalty of four, the reduction in missed severe cases exactly offsets the extra grade errors. The paired cost difference was 0.0000 (−0.0128 to +0.0125). Grade-zero recall fell by 1.54 percentage points (−2.38 to −0.71). In the overlapping strict sample of 1,216 patients, costs were 0.8357 for encoder-specific training and 0.8543 for geometry.

## What limits the referral system?

This follow-up calculation uses the encoder-specific heads throughout. The two standalone columns represent different DINOv3 workloads. Uniform referral is the expected cost of sending a random subset of the same size, computed as (1 − fraction sent) × Atto cost + fraction sent × DINOv3 cost. This follows from replacing the entire patient decision on referral.

| Cohort | Atto only | Patient-only | Direct | Uniform expectation | DINOv3 on everyone |
|---|---:|---:|---:|---:|---:|
| EyePACS | 0.8470 | 0.8330 | 0.8363 | 0.8474 | 0.8490 |
| Tianjin | 0.8768 | 0.8176 | 0.8068 | 0.7872 | 0.4288 |

On Tianjin, Atto alone correctly graded an average of 9.4 of the 364 grade-zero patients (2.58%). Each referral can fix at most one error. Even if all 100 referrals fixed a grade-zero mistake, the mean recall ceiling would be (9.4 + 100) / 364 = **30.05%** for these fixed heads. Actual recall was 14.18%. Running DINOv3 on all 500 patients reached 79.84% but used five times the referral workload and still missed an average of 4.4 of seven severe patients. On EyePACS, standalone DINOv3 reached only 16.54% grade-zero recall.

These post hoc diagnostics suggest testing how well the compact model preserves the larger model's grade-zero decisions across acquisition conditions. Evaluate routing against equal-budget uniform referral on a new cohort. Do not choose deployment thresholds on these samples.

## Design and limits

The [protocol](encoder-specific-protocol.md) was [committed before target scoring](https://github.com/mjavadzare/medical-ai-platform/commit/139b96c). We trained 20 new joint heads on the same 200 screened DeepDRiD patients using frozen ConvNeXt V2 Atto and DINOv3 embeddings. Every minibatch averaged losses on clean and transformed views. Across 30 epochs each patient saw ten resolution reductions and either 20 changes to frame geometry (frame-heavy) or 20 changes of interpolation filter (filter-heavy). See the [transform definitions](robust-grading.md). The encoder-specific assignment uses the first schedule for Atto and the second for DINOv3. Swapped reverses them. We used no consistency penalty for these schedules. The four assignments reuse the same heads across five matched seeds.

We kept the previous routers fixed. Patient-only ranks patients using Atto patient outputs and sends the top fifth, rounded up, to DINOv3. The simulation uses cached predictions for both models. Actual latency and human review were not measured. All six shared conditions reproduced the previous EyePACS means and confusion matrices on both screens. That earlier comparison motivated the current assignments, so EyePACS is a development check.

The new cohort uses [Retinal DR Longitudinal](https://huggingface.co/datasets/usama10/retinal-dr-longitudinal/tree/d6e13e91dae69f3080259afd478db92412c7f32d) from Tianjin Medical University Eye Hospital. Credit to Muhammad Usama, Emmanuel Eric Pazo, Xiaorong Li and Juping Liu (2026). Follow the [dataset card and noncommercial research terms](https://huggingface.co/datasets/usama10/retinal-dr-longitudinal#license). Only aggregate results are published. We used baseline photographs and grades only. Requiring two distinct baseline paths in the corrected manifest can select for follow-up availability. Of 572 represented IDs, 543 had two paths and 535 had both grades in 1–5. We subtracted one using the workbook definitions and checked the worse-eye field. We did not infer laterality from filenames. The patient head and the referral scores are invariant to swapping eyes. The target is the higher grade.

We screened full patients against earlier image fingerprints including all 5,000 sampled EyePACS images. We removed internal exact matches and cross-source exact or perceptual candidates (hash distance at most four). Perceptual matches may include distinct eyes. Neither screen proves identity separation or excludes overlap with encoder pretraining. No target fitting, tuning or calibration was used. The reserved APTOS outcomes and demo were untouched.

Intervals use 2,000 paired bootstrap draws stratified by observed patient grade, with the referral queue reranked each time. They condition on the fitted heads and class counts. The five runs share patients. Secondary comparisons have no multiplicity adjustment. No results here establish suitability for deployment.

## Reproduce

Start from [robust grading](robust-grading.md#reproduce) with its original checkpoints and local source caches. Run from the repository root. The chart and report tests require only the published aggregates.

```bash
python -m pip install -r requirements-external.txt
python -m modules.diabetic_retinopathy.training.encoder_specific
python -m modules.diabetic_retinopathy.evaluation.tianjin_source
python -m modules.diabetic_retinopathy.evaluation.tianjin
python -m modules.diabetic_retinopathy.evaluation.compare_encoders
python -m modules.diabetic_retinopathy.evaluation.plot_encoders
python -m pytest -q
```

[Training fingerprints](../reports/encoder_specific/training.json) · [Screening audit](../reports/encoder_specific/audit.json) · [EyePACS runs](../reports/encoder_specific/eyepacs.csv) · [Tianjin runs](../reports/encoder_specific/tianjin.csv) · [EyePACS intervals](../reports/encoder_specific/eyepacs.json) · [Tianjin intervals](../reports/encoder_specific/tianjin.json)
