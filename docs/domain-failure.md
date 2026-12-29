# Why does patient grading fail on EyePACS?

**Removing one field per eye reproduced a small part of the grade-zero failure.** With patient-only referral, correct recognition of grade 0 fell from 98.7% to 94.0% on the same DeepDRiD patients. On EyePACS it was 10.9%. Atto and DINOv3 both missed the correct grade on 78.0% of grade-zero patients in the external sample. A router choosing between these two patient decisions cannot repair those shared errors.

[Protocol](domain-failure-protocol.md) · [315 policy runs](../reports/domain_failure/runs.csv) · [Intervals and grade contributions](../reports/domain_failure/comparison.json) · [Site probes](../reports/domain_failure/probes.json) · [Previous external validation](patient-external.md)

![Grade-zero recall and the fraction of grade-zero patients misclassified by both standalone graders](../reports/domain_failure/comparison.png)

## What changes when one field is removed?

We kept both eyes, the original joint heads and all nine policies fixed. For each patient we used both fields, the first field of each eye, the second field of each eye or one of two mixed combinations. A single field receives unit attention. The primary single-field estimate averages the two same-field results after ranking referrals separately. Field numbers follow the filenames.

The table shows **grade-zero recall**. The denominator is 30 patients on DeepDRiD, 1,615 on EyePACS and 871 in the stricter EyePACS subset. All rows average the same five training seeds.

| Policy | Both fields | Field 1 | Field 2 | EyePACS | Strict EyePACS |
|---|---:|---:|---:|---:|---:|
| Patient-only | 98.7% | 92.0% | 96.0% | 10.9% | 12.0% |
| Direct severity | 98.0% | 94.7% | 96.0% | 9.3% | 10.8% |
| Low confidence | 98.0% | 95.3% | 95.3% | 9.3% | 10.6% |
| Full disagreement | 98.7% | 91.3% | 96.7% | 10.6% | 11.8% |
| Eye summaries | 99.3% | 92.0% | 96.7% | 10.7% | 12.0% |
| All conflicts first | 98.7% | 92.0% | 96.7% | 9.2% | 10.6% |
| Severe eye warning first | 98.0% | 94.0% | 96.0% | 9.1% | 10.3% |
| Atto alone | 98.0% | 91.3% | 95.3% | 11.0% | 12.1% |
| DINOv3 alone | 90.0% | 91.3% | 90.0% | 12.8% | 11.7% |

The first three columns are DeepDRiD. The two external columns use one photograph per eye. On DeepDRiD, patient-only recall reached 97.3% in each mixed combination. All routed policies referred 20 of 100 DeepDRiD patients, 458 of 2,288 EyePACS patients or 244 of 1,216 under stricter screening. The two standalone graders have different workloads. Removing a field halves the images per referral.

- **Patient-only.** The paired single-field change was −4.7 percentage points (95% interval −11.0 to −0.3). Recall declined in all five seeds. The additional gap between single-field DeepDRiD and EyePACS was −83.1 points (−88.3 to −76.3). Under stricter screening the additional gap was −82.0 points (−87.3 to −75.3).
- **Direct severity.** Removing a field changed recall by −2.7 points (−8.0 to 0.0). The remaining external gap was −86.0 points (−89.3 to −80.8).
- **Shared errors.** On DeepDRiD both graders were wrong on 0.0% of grade-zero patients with both fields, 0.0% with field 1 and 0.7% with field 2. On EyePACS the corresponding proportions were 78.0% in the main sample and 77.9% in the strict subset. Even with knowledge of the true grade and unrestricted switching, choosing between the two same-seed patient predictions could reach at most 22.0% grade-zero recall in the main sample. This bound applies only to these frozen decisions.

## How much did case mix contribute?

Patient-only exact grade error increased from 29.80% to 81.11%. The table separates the measured field change from the contributions of different grade frequencies and different performance within each grade. Positive numbers increase error or cost.

| Patient-only outcome | Field change | Grade mix | Within grades | Total change |
|---|---:|---:|---:|---:|
| Grade error, percentage points | +4.10 | −1.23 | +48.44 | +51.31 |
| Grade error, strict subset, percentage points | +4.10 | −1.83 | +48.47 | +50.74 |
| Weighted cost per patient | +0.1090 | −0.3158 | +0.5774 | +0.3705 |

Grade 0 alone contributed **41.81 points** of the 48.44-point within-grade term. Direct severity showed a similar pattern, with +4.50 points from field count, −1.76 from grade mix and +49.89 from within-grade errors. Weighted cost adds four units per severe undercall to the grade error count before dividing by cohort size. Only 121 of 2,288 EyePACS patients had grade 3–4, compared with 30 of 100 on DeepDRiD. This helps explain why grade mix has a larger effect on weighted cost.

For each grade we multiply the change in prevalence by the average loss across the two single-field datasets. We multiply the change in loss by average prevalence to get the within-grade term. This symmetric calculation averages the two substitution orders and holds the observed routing decisions fixed. It is descriptive. The within-grade term includes differences in acquisition, labels, selection and other case characteristics.

## Can the source be identified without knowing severity?

We used only patients whose two eyes were labeled grade 0. For each single-field setting, we averaged features across the eyes and trained separate logistic classifiers to distinguish the sources. Standardization used only the training patients within each of five stratified folds. The table shows mean held-out AUROC for **dataset identification**.

| Inputs | Field 1 vs EyePACS | Field 2 vs EyePACS | Field 1 vs strict | Field 2 vs strict |
|---|---:|---:|---:|---:|
| 8 × 8 field outline | 1.000 | 1.000 | 1.000 | 1.000 |
| Brightness and contrast | 0.888 | 0.829 | 0.879 | 0.826 |
| Outline and intensity | 1.000 | 1.000 | 1.000 | 1.000 |
| Atto embeddings | 1.000 | 1.000 | 1.000 | 1.000 |
| DINOv3 embeddings | 1.000 | 1.000 | 1.000 | 1.000 |

The outline uses the largest filled red-channel contour above 25. Its area covered 68.2–68.4% of the image across the middle half of DeepDRiD field 1 records, compared with 47.8–73.3% on EyePACS. Median within-field grayscale standard deviation was 33.5 and 32.1 for the two DeepDRiD fields and 24.8 for EyePACS. The shuffled-label controls ranged from 0.292 to 0.574 across these comparisons. Each held-out fold had only six DeepDRiD patients. These scores show separability in this sample. They cannot identify which image property the graders used.

## Does changing the image reproduce the failure?

We ran an [exploratory stress test](domain-stress-plan.md) after the site probes. All 400 DeepDRiD images were re-encoded for each condition. Unmodified embeddings matched the audited cache exactly. The results below average the two single-field runs and five seeds, with each variant reranked independently. All nine policies are in the [450 rows](../reports/domain_failure/stress.csv) and [summary](../reports/domain_failure/stress.json).

| Image condition | Patient-only grade-zero recall | Direct grade-zero recall | Patient-only grade error | Misses / 30 | Overcalls / 70 | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Original | 94.0% | 95.3% | 33.9% | 7.1 | 5.6 | 0.623 |
| Shrink and pad | 70.0% | 74.7% | 43.5% | 11.0 | 4.0 | 0.875 |
| Shrink and restore size | 63.3% | 64.0% | 44.7% | 9.6 | 3.6 | 0.831 |
| Lower contrast | 96.3% | 97.7% | 34.3% | 10.2 | 3.4 | 0.751 |
| Lower contrast, shrink and pad | 70.3% | 72.3% | 46.4% | 12.7 | 2.9 | 0.972 |

The final three columns also use patient-only referral. We resized from 224 to 188 pixels with area interpolation, then either added black padding or restored the 224-pixel size with linear interpolation. The drop survived restoring the size. Atto alone went from 93.3% to 60.0% grade-zero recall with the round trip. DINOv3 went from 90.7% to 81.0%. These models are sensitive to resampling. This control also changes fine detail and cannot isolate the exact mechanism.

Reducing within-field channel deviations by 25% around each channel mean left grade-zero recall high while increasing misses among grades 3–4. None of these changes reproduced the 10.9% EyePACS recall. The intervention sizes were informed by the external summaries and are exploratory.

**Next experiment.** Prioritize the two grading models. Compare a fixed preprocessing baseline with training-time variation in image scale, interpolation and field geometry, keeping separate controls for each. Track grade-zero recall alongside severe undercalls, overcalls and weighted cost. Reserve a fresh source for confirmation.

## Design and limits

The [diagnostic protocol](domain-failure-protocol.md) was committed before the field comparisons, after the external failure was already known. This is exploratory work on reused cohorts. We replayed all 135 earlier rows for two-field DeepDRiD, EyePACS and its strict subset, including the original confusion matrices. We reconstructed the image order and screening from the prior audits. The strict analysis removes internal perceptual candidates, which may include distinct images. It overlaps the primary sample. The public MFIDDR subset had only five eligible patients and no severe cases, so it could not supply a separate grading benchmark.

Each of 2,000 bootstrap draws preserves the observed number of patients at every true maximum grade. We paired source patients across fields, seeds and policies, sampled external patients independently and recomputed stable referral ranks within each draw. Percentile intervals condition on the fitted models and the grade distributions. Secondary comparisons are unadjusted. The two source fields share patients. The observed difference between sources cannot be interpreted as the effect of changing a camera.

The grading models and routers remained frozen. Only the source identification probes were fitted. No deployment changes were made. The reserved APTOS test outcomes were untouched.

## Reproduce

Complete the [external setup](patient-external.md#reproduce) first. Keep the raw source caches, audited features, heads and router records. Only aggregate results are tracked. The chart requires only the main comparison JSON.

```bash
python -m modules.diabetic_retinopathy.evaluation.shift_images
python -m modules.diabetic_retinopathy.evaluation.compare_domain_failure
python -m modules.diabetic_retinopathy.evaluation.shift_probes
python -m modules.diabetic_retinopathy.evaluation.shift_stress
python -m modules.diabetic_retinopathy.evaluation.plot_domain_failure
python -m pytest -q
```
