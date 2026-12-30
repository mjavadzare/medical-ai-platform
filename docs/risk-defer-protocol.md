# Risk-constrained learning to defer

Lock before fitting. The [risk KD study](risk-kd.md) motivated controlling the decision after referral. EyePACS and Tianjin have informed the research. Use only 200 screened DeepDRiD patients to learn policies. Keep the old grading models, argmax decisions, historical router coefficients, target screens and APTOS test reservation unchanged. Referral sends a whole patient to DINOv3. No human outcomes are available.

## Primary test

Compare the constrained router against the previous patient-only router on the same combined KD Atto and filter-heavy DINOv3, referring 20% rounded up. Use the higher reference grade. Require the upper paired 95% endpoint for the change in severe overcall rate to be below zero and the upper endpoint for the change in severe miss rate to be at most +2 percentage points on each main cohort. This exploratory tolerance is inherited from risk KD. Report failure even if another capacity looks better.

Use 2,000 shared grade-stratified patient resamples, reranking referrals within each draw and averaging matched seed differences. Condition on fitted models and observed grade counts. Repeat on overlapping strict screens. Tianjin has seven severe patients and one on the strict screen. No population safety guarantee follows.

## Source predictions

For each of the five matched seeds and five existing outer patient folds, fit the original filter-heavy teacher on the other four folds. Reproduce its saved two-field predictions. Fit combined and joint risk KD students on those same training patients with new five-fold inner teacher targets. Refit normalization inside folds. Keep both eyes, fields and image variations of the outer patient out of all these fits. Simulate one field per eye by using the first and second fields separately on the held-out patients. The two field runs share patients.

## Policy

Fit three standardized ridge regressions per seed and student with the previous full symmetric Atto features and ridge strength 50. Predict how much referral reduces weighted cost (one per grade error plus four extra per severe miss), overcall indicator and miss indicator. Rank by predicted cost improvement plus two nonnegative multiples of the predicted reductions in overcalls and misses. No teacher inputs or labels enter the score at evaluation.

For each student and capacity choose one pair of multipliers shared over seeds from the Cartesian product of 0, 0.25, 0.5, 1, 2, 4, 8, 16 and 32. Evaluate actual post-referral mistakes on the source training predictions, ranking each seed and field separately. Require at least one percentage point fewer overcalls among grades 0–2 and no higher miss rate among grades 3–4 than the historical patient-only rule on average. Among feasible pairs minimize mean cost. If infeasible minimize summed positive rate violations first, then cost. Break ties by smaller sum of weights then smaller overcall weight. Report feasibility. These are router training objectives on out-of-fold grader outputs. They are not independent performance estimates.

## Secondary comparisons

Compare 10%, 20%, 30% and 40% referral with exact counts rounded up. Report standalone Atto, DINOv3 on everyone, patient-only, direct severity, low confidence, unconstrained cost regression and expected uniform referral at equal capacity for both combined KD and joint risk KD. Include whole-system risk and retained Atto error versus coverage. Replay prior patient-only and direct severity results at 20%. Check the previous encoder-specific training and other historical policies at their published capacity. Report costs and paired changes separately by site. All secondary analyses are descriptive and have no adjustment for multiplicity.
