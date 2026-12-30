# Risk-controlled grade-zero cascade protocol

Freeze before evaluating the cascade. This retrospective simulation connects [calibrated zero calls](risk-adaptation.md) to [joint risk KD and constrained referral](risk-defer.md). The goal is one grade per patient under a fixed specialist budget. All sites have informed the research.

## Patients and costs

Reproduce the previous held-out gate calls on EyePACS, Tianjin, ODIR and their overlapping strict screens. Use the same five patient folds and ten repeats, with 100 local patients for head fitting and 100 disjoint patients for calibration per fit. Repeat with 25/25 on every screen. Strict Tianjin supports only 25/25. Calibration uses the earlier one-sided rank rules, with no outcome-based threshold selection. ODIR grades are keyword proxies. Reserve APTOS test outcomes.

Cross every repeat with all five matched grader seeds. Predict worse-eye grade 0–4, charge one for any exact-grade error plus four more for a true grade 3–4 predicted below 3. Refer exactly ceil(0.20 N) whole patients to the frozen DINOv3 grader using the established Atto queue and stable tie handling. All decisions are simulated from frozen outputs. The specialist is a model and these experiments do not benchmark latency.

## Primary policy

Use only Atto features and predictions before referral. A candidate zero requires agreement of the projected and source heads at their separate nonzero-calibrated cutoffs. Protect all original referrals and all Atto grade 3–4 decisions from early exit. Accept remaining candidates as zero, retain joint risk KD Atto grades for the other nonreferred patients, and use the DINOv3 patient grade on every referral. Protected exits use the Atto grader for the veto. This preserves every baseline severe decision and every referral by construction. It can still turn an existing severe miss into a zero and increase false zeros. A disabled gate reverts to the reference.

## Comparators and checks

- Replay the original patient-only system, joint KD with the constrained and group DRO queues, and the prior guarded multiplier. Keep the same total capacity. Compare the less restrictive projected head, 95% confidence rule, severity-aware rule and all-label source calibration with the same protections. Also examine protected DINOv3 agreement as a feature-cost diagnostic requiring the large encoder on everyone.
- Test a literal early exit on Atto agreement before five-grade decisions and a second variant vetoing Atto grades 3–4. Refill released slots by constrained priority among unresolved patients. Preserve the original number of referrals inside each held-out fold to prevent a learned gate in one fold affecting decisions in another. If too few remain, cancel the highest-priority candidate exits first. The reference quota and rank depend on frozen Atto scores alone.
- Verify the old gate counts by repeat and grade band and historical five-grade confusion matrices by seed. Record final confusion matrices, exact error, macro recall, zero recall, false zeros among grades 1–4, severe-to-zero and any severe miss among grades 3–4, cost, exits, referrals and changes to the queue. Count both corrected zeros and new errors. The gate's error target does not bound the final system's error.

## Primary comparison

On each main site at 200 labels compare protected Atto agreement with the unchanged constrained system. Use 2,000 paired grade-stratified patient bootstrap draws. Rerank the constrained queue within each draw. Average ten repeat decisions and five paired seeds, retaining patient dependence. Report percentile 95% intervals conditional on trained heads, calibration sets and grade counts, without multiplicity adjustment.

Require lower weighted cost (upper difference endpoint below zero), improved grade-zero recall (lower endpoint above zero), at most two percentage points added false zeros (upper endpoint) and no increase in severe misses or severe-to-zero (upper endpoints at most zero). Require all three main sites to pass. These are research criteria. Seven severe Tianjin patients and one in strict Tianjin cannot establish safety. Treat other contrasts as descriptive. Keep the deployed code and research reference unchanged.
