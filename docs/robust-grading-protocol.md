# Robust grading under scale, frame and interpolation changes

Freeze before fitting. Start from [the failure analysis](domain-failure.md) at 031d6ee. EyePACS informed this design. It is now a reused evaluation cohort. No target images, statistics or labels enter the training pipeline. Preserve the 697 reserved APTOS outcomes and current serving models.

## Controlled training

Rebuild the 200 screened DeepDRiD training patients in the original order and verify image and label hashes. Freeze both encoders. Retain the original clean training means and scales, joint eye and patient architecture, five seeds, optimizer, batches, order and 30 epochs. Verify the ten original joint fits. Use one deterministic transformed copy per training image per family, with settings assigned from seed 42 at patient level and shared by both eyes, both fields and both encoders.

- **Resolution** reduces an existing 224-pixel frame to 128, 160 or 192 pixels by area interpolation and restores it with bilinear interpolation.
- **Geometry** fits the full native image into a smaller rectangle on a black 224-pixel canvas using Lanczos. Vary width, height and placement without cutting out the field.
- **Interpolation** changes native-to-224 resizing from Lanczos to bilinear, bicubic or box filtering.
- **Mixture** cycles through the three families for each patient with a staggered start. Each family appears in ten epochs per patient.
- **Mixture with consistency**, the primary model, adds a unit-weight Jensen–Shannon divergence between clean and altered grade distributions, averaged across the eye and patient tasks.

Every augmented update averages original and transformed ordinal objectives for the same patients. Only the final arm adds a consistency penalty. The paired inputs increase head computation per update. No extra optimizer steps or additional inference passes are allowed. Keep all original policy coefficients fixed to isolate the effect of training the graders. Recompute priorities and decisions for each head.

## Comparisons

The primary contrast is mixture with consistency minus original grading under the patient-only router on all 2,288 screened EyePACS patients. The primary endpoint is grade-zero recall. Report weighted cost, exact grade error, severe misses and overcalls alongside it. Cost adds four units per severe miss to the number of wrong patient grades before dividing by cohort size. A gain in grade-zero recall alone cannot establish improved grading. Reuse all nine policies, including direct severity, at their previous patient budgets. Repeat on the stricter 1,216-patient subset and on clean DeepDRiD validation patients with two fields and each single field.

Resample patients within true grade 2,000 times (seed 42), rerank stable referrals within each draw, pair the same indices across methods and five seeds and report percentile 95% intervals conditional on the fitted models. Also compare the primary model with the mixture without the penalty. Recheck the previous single-field resolution, padding, contrast and combined stress tests on the same 100 DeepDRiD patients. Report all arms without tuning on outcomes. All results are exploratory.
