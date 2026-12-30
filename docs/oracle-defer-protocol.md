# Oracle referral and complementarity analysis

Freeze before computing oracle results. Use the [group DRO study](dro-defer.md) at commit 2f76b72. Reuse its six main and strict samples from EyePACS, Tianjin and ODIR, five matched seeds, argmax grades, whole-patient decisions and worse-eye references. All three datasets have informed research. Keep the APTOS test outcomes reserved. No fitting, new labels or per-patient exports.

## Primary estimand

For each site separately, estimate the mean cost reduction available to a perfect router relative to **joint risk KD with risk-constrained referral at exactly 20%**, rounded up. Cost equals one per wrong grade plus four extra per missed grade 3 or 4. The oracle sees both predictions and the label. Rank by realized Atto cost minus DINOv3 cost with the same stable ordering as the historical policies. Take exactly the specified number. This is a retrospective bound conditional on two frozen grades for each patient and seed. It cannot serve as an inference policy.

Break observed cost into three additive terms.

1. Pair floor with free choice per patient, equal to the both-wrong fraction plus four times the fraction of all patients missed as severe by both graders.
2. Cost of the exact workload, equal to the fixed-budget oracle minus the pair floor. Separate missed positive gains from any cost of forced harmful assignments by also allowing unused slots.
3. Routing gap at equal workload, equal to the policy cost minus the fixed-budget oracle.

Report the floor and gap as fractions of the reference cost. Compare relative to Atto alone and estimate the share of the available improvement captured, undefined if the oracle cannot improve on Atto. Report point estimates and 95% percentile intervals for the primary gap and floor using 2,000 shared grade-stratified patient bootstrap draws. Rerank both policies inside each draw per seed, then average over seeds. Condition on the fitted models and observed class counts. No success threshold, pooled site inference or clinical claims.

## Complementarity and controls

Cross-tabulate exact correctness, identical wrong predictions versus different wrong grades, severe misses and overcalls for the pair overall and by observed reference grade. Report positive, zero and negative cost gains, realized benefits and harms in the referral queues and severe rescues and newly missed cases. Optimize exact error separately from cost. Give the overcall range among tied optimal cost rankings. Report the minimum capacity required to capture all positive gains. Distinguish errors shared by these two fixed predictions from intrinsically unavoidable errors.

Replay all 2,400 previous rows. Compare joint and combined KD at 10%, 20%, 30% and 40%, plus older students at 20%, each against its own pair ceiling. Include expected uniform referral, the preceding DRO rule, direct severity and other published controls when available. Analyze strict screens as overlapping sensitivity samples. ODIR uses diagnostic keyword proxies. Tianjin has seven severe cases on the main screen. Treat secondary comparisons as descriptive.
