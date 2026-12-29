# Encoder-specific training plan

Freeze the following choices before scoring either site. The earlier EyePACS study motivates this design. Reuse EyePACS as a development check and use [Tianjin baseline photographs](https://huggingface.co/datasets/usama10/retinal-dr-longitudinal/tree/d6e13e91dae69f3080259afd478db92412c7f32d) as the new evaluation. No target fitting, calibration or rerouting adjustments. Leave the reserved APTOS outcomes untouched.

## Intervention

Use the same frozen encoders, DeepDRiD patients, transforms, clean normalization, ordinal objective, five seeds and 30 epochs as [robust grading](robust-grading.md). Pair each clean example with one altered version, without the consistency penalty. Atto uses two geometry epochs and one resolution epoch per cycle. DINOv3 uses two interpolation epochs and one resolution epoch. Stagger cycles by training patient index. Compare against swapping the schedules and giving both models either schedule, plus all six previous shared conditions. The hypothesis is that limiting frame variation for DINOv3 will improve the combined system.

## Primary comparison

Compare mean patient cost against shared geometry under the frozen patient-only router at the original 20% referral budget on screened Tianjin. Lower is better. Count a wrong grade once and add four for a missed grade 3 or 4. Report exact grade error, grade-zero recall, severe misses and severe overcalls together. Use 2,000 paired, grade-stratified patient resamples, reranking referrals and sharing draws across seeds. Condition intervals on observed grades, skip empty strata and omit undefined rates. All other contrasts, including direct referral and standalone encoders, are descriptive. Do not pool sites or select a new configuration on Tianjin.

## Cohorts

Use both previous EyePACS screens. Include only Tianjin IDs with exactly two distinct baseline images in the corrected manifest and both baseline workbook grades in 1–5. Subtract one and check the maximum against the worse-eye column. Use no follow-up images. Filename order is unreliable for laterality. Restrict outcomes to symmetric patient predictions and scores. Use the previous full-frame Lanczos pipeline and single-field handling. Exclude entire patients with internal exact duplicates or exact or perceptual candidates against earlier sources including EyePACS and MFIDDR. Additionally exclude internal perceptual candidates in a sensitivity analysis. Fingerprints cannot establish identity across datasets or pretraining independence. Treat sparse severe strata as descriptive even if a bootstrap interval is narrow. Keep all individual records local.
