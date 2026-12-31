# Locked severe-case validation protocol

Freeze before extracting new cases or computing their outcomes. Start from the [asymmetric study](asymmetric-cascade.md) at ee8e376. Evaluate patient generalization within EyePACS. This cannot establish performance at a new site, expert adjudication or clinical safety.

## Two disjoint samples

Reuse the [version 7 archive](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized/versions/7) and the previously pinned hash ordering of 17,563 bilateral EyePACS IDs. Exclude all first 2,500 development IDs including rejected records. Take the next 1,500 without regard to grade for a representative workload check. Among all remaining 13,563 take every patient with a worse-eye label of 3 or 4 for the primary risk audit. No replacement, interim analysis, optional stopping or label correction. Keep the two samples separate.

Use original uncropped files, full-frame 224 RGB preprocessing and existing encoders. Screen both groups jointly against all prior image banks including the entire development draw and eligible ODIR pairs. Remove patients with exact matches internally or exact or perceptual matches across banks (pHash distance at most four). Also report the stricter internal perceptual screen. Record both pre- and post-screen grade counts. Do not publish individual data. The provided labels have no independent adjudication for this study.

## Fixed policies

Use the first established grader seed (10) for primary inference and the other four as sensitivity checks. For every seed, use one fixed 200-label adaptation sample from the screened development EyePACS cohort, the first 200 entries of NumPy default_rng(42).permutation in its existing order. Train on the first 100 and calibrate and select on the next 100 using the earlier rules. Keep a reference fallback even if no gate is selected. Compare constrained referral, projected alone, agreement, confidence and the asymmetric selection with its previous ablations. Also report Atto alone and DINOv3 alone. No patient in either new sample enters fitting, selection or threshold calibration.

For the severe audit, freeze the referral threshold at the lowest score sent by the original 20% constrained queue on development patients. Refer scores at or above this value. This patient-wise rule avoids ranking within a severe-enriched test batch. Its realized workload is allowed to vary. For the separate all-grade sample, also rerank at exactly ceil(20% of N) as before. Report cost and grade-zero recall only on all-grade data. The binomial tests do not certify a batch-dependent queue.

## Statistical decision

Use one worse-eye observation per patient. For the primary asymmetric policy, require simultaneous one-sided upper bounds at or below the following research limits.

- Severe-to-zero among grades 3–4 at most 5% (the earlier severe gate target).
- Any severe miss, final grade below 3, at most 20%.
- Additional severe zeros versus constrained referral at most 1% of severe patients. The protected gate can only add zeros. Also retain the previous separate descriptive check of zero observed additions.

Use [exact binomial limits](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm) at alpha 0.05/3 per endpoint for family confidence of at least 95% under independent, identically distributed Bernoulli outcomes conditional on the frozen policies and screening. Include event counts, maximal passing counts, and grade-specific results. No pooling across seeds or screens. No substitution of a better seed, alternative rule or different margin after evaluation. No active adaptation claim for a fallback or an unchanged gate. These are newly specified research tolerances without clinical validation. Historical outcomes are context only. No use of reserved APTOS outcomes.

## Supplemental analysis fixed after development replay

Before any new outcomes were scored, development-only replay selected the reference for seeds 10, 20 and 30. It selected projected grade 1 at the 75th percentile for seed 40 and agreement grade 1 at the 75th percentile for seed 50. Keep seed 10 primary. Separately evaluate the two active policies as one secondary family with alpha 0.05/6 for each of their six bounds. Report both without selecting a winner. Require all six to pass for the secondary family. The two families have separate confidence statements. Record the number of grade changes on the workload sample to distinguish a fitted rule from an active change in practice.
