# Asymmetric cascade decision learning

Freeze before computing new outcomes. Follow up the [protected cascade](risk-cascade.md) on the same retrospective cohorts. Use only Atto upstream. Preserve all constrained referrals, exactly ceil(20% of the cohort), and Atto grades 3–4. Only Atto predictions of 1 or 2 may change to zero. Keep the frozen joint KD and DINOv3 graders and the reserved APTOS test set untouched.

## Research loss

Rows are true grade, columns predicted grade. These are illustrative research weights chosen before evaluation. They have no clinical validation.

| Grade | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 2 | 3 | 4 |
| 1 | 1 | 0 | 1 | 2 | 3 |
| 2 | 3 | 1 | 0 | 1 | 2 |
| 3 | 12 | 7 | 5 | 0 | 1 |
| 4 | 16 | 10 | 7 | 2 | 0 |

Also score every action with historical loss, one per grade error plus four per severe miss. For sensitivity halve and double only the extra cost of predicting zero instead of one for grades 3 and 4, without reselection.

## Fitting and selection

Reuse the previous patient folds, ten nested permutations and five grader seeds. At 200 labels per fit, use 100 to train the projected zero head and 100 to calibrate ranks and learn a decision rule. Repeat at 25/25. Strict Tianjin supports only the smaller budget. Use a separate rule per fold, seed and repeat. No specialist scores enter the gate. No test features set veto thresholds.

1. Reuse both source and projected Atto heads. Compare projected alone and agreement, each at the previous 10% one-sided nonzero rank. Generate calibration actions with each patient's own label and score excluded from both rank cutoffs. Use the full calibration partition for held-out actions.
2. Among Atto grades 1–2, veto high normalized five-grade entropy above the 75th percentile on the fitting prefix. Vary the upper limit on Atto probability mass at grades 3–4 over fit-prefix percentiles 10, 25, 50, 75 and an unrestricted option. Consider allowing grade 1 alone or both grades. Use all fit patients to compute percentiles. Include the unchanged reference.
3. Evaluate rules on the calibration partition before referral. Require zero additional severe-to-zero calls and at most two percentage points of additional false zeros among grades 1–4. Without a severe calibration patient, fall back to the reference. Constraints are empirical and cannot certify population risk. Using calibration labels for selection precludes a split-conformal guarantee for the selected rule.
4. Compute the nondominated feasible set for lower incremental asymmetric cost, lower added false zeros and more recovered zeros. Minimize cost on this frontier, then minimize added false zeros, maximize recovered zeros and prefer the first policy in a fixed conservative ordering. The reference comes first, then agreement before projected, grade 1 before both grades, lower risk limits first. No target test labels enter selection.

## Analysis

Compare with constrained referral, protected agreement, projected and the earlier confidence gate. Ablate entropy alone on agreement, removal of the entropy veto from selection, removal of the separate severe guard and fallback, and substitution of historical loss for selection. Keep all comparisons at identical referral capacity. Verify prior confusion counts by seed and repeat.

Primary contrast is selected versus constrained at 200 labels on each main site. Use 2,000 paired grade-stratified patient resamples, rerank the queue for each draw, and average matched gates and seeds. Report conditional 95% percentile intervals without multiplicity adjustment. Require upper endpoints below zero for asymmetric cost, at most +2 points for false zeros and at most zero for both severe-to-zero and severe misses. Require the lower grade-zero recall endpoint above zero. All main sites must pass. Other analyses are descriptive. Report fallback frequency, policy use and uncertainty from sparse severe patients. Strict screens overlap the main cohorts. ODIR grades are keyword proxies.
