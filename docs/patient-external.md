# External evaluation of patient-only referral

**The patient-only router reduced weighted cost slightly on EyePACS, but grading transferred poorly.** The cost reduction against direct severity referral was 0.0083 per patient. It came with 27.4 additional severe overcalls on average. The patient-only system assigned an incorrect grade to 81.11% of patients. Keep direct referral as the research comparator. Address the grading failure before considering a change to the referral policy.

[Locked protocol](patient-external-protocol.md) · [Overlap audit](../reports/patient_external/audit.json) · [135 per-seed results](../reports/patient_external/runs.csv) · [Paired comparisons](../reports/patient_external/comparison.json) · [Confusion matrices](../reports/patient_external/confusion.json)

![Paired differences in weighted cost and severe misses on EyePACS](../reports/patient_external/comparison.png)

## Primary result

The [earlier exploratory comparison](disagreement.md) on 100 DeepDRiD patients gave a cost difference of −0.016 (95% interval −0.102 to +0.064). We froze the policies before external scoring at [7606713](https://github.com/mjavadzare/medical-ai-platform/commit/7606713). Here the comparison is patient-only minus direct referral on **2,288 new bilateral records**, including 121 patients graded 3–4. Both policies delegated 458 patients and used the same grading models.

- Cost decreased in all five seeds. The paired mean difference was **−0.0083** (95% interval −0.0150 to −0.0016). Exact grade error decreased by 0.52 percentage points (0.13 to 0.87).
- Misses fell from 43.8 to 42.0 among 121 severe patients. The change per 1,000 patients was −0.79 (−2.01 to +0.44). The evidence for fewer severe misses is inconclusive.
- Overcalls increased from 229.2 to 256.6 among 2,167 patients below grade 3. The change per 1,000 patients was +11.98 (+9.09 to +14.77). The cost function gives these errors the same weight as any other incorrect grade without a severe miss.
- The patient-only policy changed 133 of 458 slots on average. Both rules corrected 6.8 Atto misses. Patient-only introduced 1.6 new misses through referral, compared with 3.4 for direct severity.

## How the prior methods performed

Means across the original five seeds. Misses are true grades 3–4 predicted below 3. Overcalls are the reverse. MAE is in grade units. Each referred patient contributes both images.

| Policy | DINOv3 patients | Cost | Misses / 121 | Overcalls / 2,167 | Grade error | Patient MAE |
|---|---:|---:|---:|---:|---:|---:|
| Atto alone | 0 | 0.8935 | 47.2 | 250.2 | 81.10% | 1.274 |
| DINOv3 alone | 2,288 | 0.8878 | 64.6 | 78.6 | 77.49% | 1.166 |
| Low confidence | 458 | 0.9085 | 54.2 | 180.2 | 81.37% | 1.248 |
| Direct severity | 458 | 0.8928 | 43.8 | 229.2 | 81.63% | 1.261 |
| All conflicts first | 458 | 0.8966 | 45.4 | 215.8 | 81.72% | 1.257 |
| Severe eye warning first | 458 | 0.8914 | 40.6 | 248.4 | 82.05% | 1.275 |
| Patient-only | 458 | 0.8845 | 42.0 | 256.6 | 81.11% | 1.252 |
| Eye summaries | 458 | 0.8855 | 42.2 | 250.2 | 81.17% | 1.244 |
| Full disagreement | 458 | 0.8884 | 44.6 | 231.0 | 81.04% | 1.240 |

The patient-only cost difference against low confidence was −0.0240 (−0.0339 to −0.0138). The smaller differences against full disagreement and eye summaries were inconclusive. Prioritizing a severe eye warning gave the fewest observed misses. These are secondary comparisons without adjustment for multiple testing.

## What went wrong with grading?

The [post hoc matrices](../reports/patient_external/confusion.json) give mean patient counts with true grades in rows and predictions in columns. Of 1,615 patients labeled grade 0, the patient-only system correctly graded just 175.4 on average (10.9%). It assigned 707.0 to grade 1 and 573.8 to grade 2. On DeepDRiD it had correctly graded 29.6 of 30 grade-zero patients (98.7%). Both standalone models also struggled on EyePACS, with grade-zero recall of 11.0% for Atto and 12.8% for DINOv3.

As a post hoc check on class imbalance, predicting grade 0 throughout would cost 0.5057 per patient under this experimental weighting and miss all 121 severe cases. That extreme example illustrates why cost alone cannot select a useful system. The data cannot separate the effects of a different acquisition source, a different case mix and fewer fields per eye.

## Screening and sensitivity

We drew 2,500 complete pairs without grade stratification from 17,563 bilateral records in the [resized EyePACS release, version 7](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized/versions/7), based on the [EyePACS competition training split](https://www.kaggle.com/c/diabetic-retinopathy-detection/data). This project used the sample only for evaluation. The 5,000 images had no exact RGB matches within the sample or against 6,422 prior images and fingerprints. A perceptual hash distance of at most four flagged 360 cross-source pairs covering 212 sampled patients. We removed these patients in full. These flags can include visually similar but distinct photographs. Identity across sources and overlap with encoder pretraining are unknown.

There were also 4,885 internal perceptual candidate pairs before exclusions. Removing all internally flagged patients as well left **1,216 patients**, 63 severe and 244 referrals. Cost was 0.8692 for patient-only and 0.8743 for direct referral. The paired difference was −0.0051 (−0.0143 to +0.0036). This narrower sample overlaps the primary cohort and the interval includes zero. The grade-zero problem persisted with 104.6 of 871 correctly graded on average.

## One field versus two

The models were trained on two fields per eye. EyePACS provides one. We resized full-frame RGB images to 224 × 224 with Lanczos and encoded each once. Repeating its embedding in both field slots gives the same value as a single field with unit attention. We verified this in a test. Patient-only describes the referral inputs. Both eyes still contribute to the Atto patient head.

For a supplemental check with two real fields per eye, we used the first two fields from both [official MFIDDR example folders](https://github.com/mfiddr/MFIDDR/tree/801aba2db3daf084345833886a2d036207d5ce6f/sample) from Luo et al., [Information Fusion, 2026](https://doi.org/10.1016/j.inffus.2026.104363). The full dataset requires a separate application. Of 12 public examples, seven were excluded by the same cross-source screen including comparison to EyePACS. All five remaining patients were grade 0. Patient-only and direct referral each sent one patient to DINOv3 and both had 100% grade error. QWK and MAE for the empty subgroup with unequal eye grades are unavailable. This sample cannot validate severe-case performance with two fields per eye.

## Methods and limits

The target is the higher labeled eye grade. Cost equals one unit per wrong patient grade plus four extra per severe miss, divided by patient count. The direct rule adds four times the probability of grades 3–4 to uncertainty (one minus maximum probability) when the predicted grade is below 3. Patient-only predicts cost savings from Atto patient outputs alone. DINOv3 replaces all three grades on referral. This is a retrospective batch simulation with cached features. Human review and latency were not measured.

We verified the original records and replayed all 45 DeepDRiD rows. No fitting, calibration or tuning used the new cohorts. Each of 2,000 paired bootstrap draws resampled patients with both eyes and reranked referrals. The same draws were shared across policies and seeds. We averaged paired seed differences within draws. Percentile intervals condition on the fitted models. Count differences in JSON use the entire cohort as denominator. The demo and reserved APTOS test outcomes were untouched.

## Reproduce

Complete the [previous referral setup](disagreement.md#reproduce) including prior source caches for overlap screening. The download needs about 1.3 GB of EyePACS archive ranges plus the MFIDDR sample files. Only aggregate reports are tracked.

```bash
python -m pip install -r requirements-external.txt
python -m modules.diabetic_retinopathy.evaluation.patient_frozen
python -m modules.diabetic_retinopathy.evaluation.patient_sources
python -m modules.diabetic_retinopathy.evaluation.patient_data
python -m modules.diabetic_retinopathy.evaluation.compare_patient_external
python -m modules.diabetic_retinopathy.evaluation.patient_confusion
python -m modules.diabetic_retinopathy.evaluation.plot_patient_external
python -m pytest -q
```
