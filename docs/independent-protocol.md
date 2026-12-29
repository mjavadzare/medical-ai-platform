# Independent external validation protocol

Lock before model scoring. Test the [existing deferral study](severity-defer.md) at commit 8a132e9 on the [DeepDRiD regular fundus validation cohort](https://github.com/deepdrdoc/DeepDRiD/tree/56d8af71319803150d0e7b90533e0918c7bf85ee/regular_fundus_images/regular-fundus-validation). This labeled partition is new to the project. The earlier APTOS, IDRiD, Messidor-2 and DDR data have already informed development. The name “validation” is from the data provider. All new rows are evaluation-only.

## Cohort and audit

Use the complete 400-image partition. Verify the pinned label table, image blobs and four views per patient. Use the grade for the photographed eye, require agreement across its two fields, and include all quality levels. Resize RGB directly to 224 × 224 with Lanczos. Group by provider patient ID. Sort by image ID for reproducible tie handling.

Compare the resized RGB and perceptual hashes against the APTOS manifest, IDRiD, previous Messidor-2 and DDR samples (including the extra ungradable probes), and within the new cohort. Exclude whole patients involved in exact matches. Preserve the natural case mix otherwise. As a sensitivity analysis exclude patients involved in any perceptual candidate at Hamming distance ≤4. Such matches alone do not prove duplication. Report attrition. Patient linkage across datasets and overlap with encoder pretraining cannot be proven absent.

## Locked analysis

- Use the previous frozen encoders, teacher ensemble, all eight student training objectives, five seeds and existing routers. No refitting, target calibration, quality filtering, policy selection or change to deployment. Check historical outputs before evaluating the new cohort.
- The sole primary comparison is learned reduction in cost (gain_5) minus low-confidence referral (soft) with the same soft KD student and DINOv3 fallback. Keep the lowest-scoring floor(0.8 × images) student grades with stable ties. Replace the rest by the teacher grades. As before, system cost per image counts correct grades as zero, true grades 3–4 predicted below 3 as five, and other errors as one.
- Use 2,000 paired patient bootstrap draws (seed 42) with replacement, including all views of each sampled patient. Rerank within every draw, averaging paired differences across the five matched seeds. Report the percentile 95% interval. A negative change favors the learned rule.
- Secondary comparisons include the direct severity score against confidence and learned reduction, all prior routing policies, standalone teacher and student, and strict score thresholds from the same APTOS calibration half. Report overall errors, severe undercalls, corrected and introduced errors, and grade metrics. Analyze patient-level occurrence of at least one severe undercall as a secondary outcome. Compare development and external results within cohorts. Other contrasts are descriptive.
- An automated fallback is a second grader. No human decisions are observed. This project-level holdout does not establish clinical readiness.
