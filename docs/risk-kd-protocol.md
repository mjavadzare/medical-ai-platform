# Risk-constrained distillation plan

Lock before fitting. Use only the 200 DeepDRiD training patients and the [previous out-of-fold teacher targets](domain-kd.md). EyePACS and Tianjin motivated this experiment and remain exploratory. Use neither for fitting, early stopping, calibration, threshold selection or changing weights. Keep the 697 APTOS test outcomes reserved. No serving changes.

## Primary question

Does the joint constraint reduce severe overcalls relative to combined distillation while preserving its severe miss rate? Evaluate standalone Atto first. A severe decision is an argmax grade of 3 or 4. Overcall rate is conditional on grades 0–2, miss rate on grades 3–4. For a favorable result require both a negative upper endpoint for the overcall rate difference and an upper endpoint no greater than +2 percentage points for the miss rate difference, separately on both main sites. This tolerance is an experimental choice. These retrospective checks provide no clinical or distribution-free guarantee. Report the actual rates, counts and intervals even if the check fails.

## Training

Replay the combined Atto head for each of five seeds. Keep its paired inputs, supervised and distillation losses, architecture, optimizer and 30 epochs. For the patient logits define a soft severe decision by applying a sigmoid to the maximum severe logit minus the maximum nonsevere logit. Use its mean on nonsevere patients and the mean complement on severe patients as conditional risk surrogates. Average clean, geometry and resolution risks with weights 1/2, 1/3 and 1/6 to match the frame-heavy training schedule. Use each seed's final combined model on the training set as its reference.

Train five arms per seed. Leave the first ten epochs unchanged. Starting after epoch ten, measure both risks after each epoch on all training patients and update nonnegative multipliers by five times the signed gap to the limit, clipping to [0,10]. Apply the new multipliers in the next epoch to paired minibatch risk estimates with inverse source group frequencies. Report final feasibility separately from evaluation outcomes. No checkpoint selection.

| Arm | Overcall surrogate limit | Miss surrogate limit | Addition |
|---|---:|---:|---|
| Fixed | None | None | Fixed overcall multiplier 1 after warmup |
| Overcall only | 80% of reference | None | Adaptive overcall multiplier |
| Joint (primary) | 80% | 100% | Two adaptive multipliers |
| Tight | 60% | 100% | Stronger overcall constraint |
| Joint + Brier | 80% | 100% | Also minimize binary severe Brier loss with unit weight after warmup |

## Evaluation

Reuse the same single-field patient pairs, strict screens, full-data DINOv3 fallback and frozen referral rules. Replay previous methods including original training, encoder-specific training, consensus and combined KD. Report patient cost (one per grade error plus four extra per severe miss), grade-zero recall, Brier scores and uncertainty gap to the teacher. Check thresholded decisions independently of training surrogates. Use fixed 20% referral rounded up for patient-only and direct severity and report expected uniform referral cost. No tuning on either cohort.

Use 2,000 paired whole-patient resamples stratified by observed grade, reranking referral within each draw and averaging matched seed differences. Compare joint versus combined for standalone and patient-only. Report both overlapping strict subsets as sensitivity checks. All ablations and referral comparisons are secondary. Intervals condition on the observed grade counts and fitted models. In particular Tianjin has only seven severe patients and one in the strict subset. Do not interpret its intervals as population safety bounds.
