# Local calibration and adaptive conformal protocol

Freeze this design before computing new outcomes. The [earlier transfer benchmark](conformal-risk.md) already exposed both cohorts. These are retrospective image-level simulations with known dataset shift. Keep all six static five-head models frozen. Preserve the 697 reserved APTOS test images and leave serving unchanged.

## Sampling

Primary model is static DINOv3 source GroupDRO. Use the perceptual screening mask for the main comparison (216 Messidor-2 and 215 balanced-sample DDR images remaining). Repeat on both full cohorts as a sensitivity analysis. No patient identifiers are available for enforcing patient separation. Within each sample, permute indices without consulting grades using NumPy default_rng seeds 100–129. Reserve the first 100 images for local calibration and use its nested prefixes of 10, 25, 50 and 100. Evaluate every policy on the same remaining images in the same order per split. Unused calibration images stay excluded. These orders simulate streams without timestamps. Treat the two datasets as proxies for sites.

## Fixed policies

Replay the original predictions and APTOS thresholds before comparing on the new evaluation subsets. Include the previous nominal 80% confidence rule and full acceptance. Compare APTOS with target-only recalibration of all four [set methods](conformal-protocol.md) at 90%, severe CRC at 10% and confidence at 20% conditional error. Keep the original ten confidence candidates and the same 0.05/30 per-candidate allocation. Count failed certification as no acceptance. For fewer than nine severe calibration labels the CRC fallback refers every low prediction. Track this separately. For small grade strata Mondrian may include a grade by default.

## Online policies

Start from 50 local LAC scores. After predicting, reveal every label, including those for referrals. Compare a rolling 50-score window using the fixed 90% target with an [adaptive conformal inference](https://arxiv.org/abs/2106.00170) update on the same window. Start at alpha = 0.10. On each revealed outcome add 0.02 × (0.10 − miss) to alpha, using the miss at prediction time. Use the split-conformal rank ceil(51 × (1 − alpha)), returning all grades above rank 50 and no grades below rank one. Do not clip alpha. Allow feedback from image t before predicting t + 1 or, in a delay stress test, t + 10. Reset between streams. No online tuning of the heads or risk policies.

## Reporting

Primary comparisons are source LAC vs local LAC with 50 labels and immediate ACI vs immediate rolling LAC. Report inclusion, mean size, grade-specific coverage, singleton acceptance, full sets, and minimum coverage in any 30 consecutive predictions. Show between-split variation and paired differences. Report retained exact error, workload and retained severe misses among all severe labels separately. Aggregate counts across equal-length replays. Quantiles across splits describe sensitivity to sampling and order, with no independent-trial inference. Online methods use additional feedback, so they do not share a total label budget with fixed policies. No claims of clinical validity or guaranteed coverage under shift.
