# Domain shift failure analysis plan

Start from [the external study](patient-external.md) at df28684. The grade-zero failure is known. This is a diagnostic analysis of reused data. Do not train or tune the grading models, change the routers or select a winning field. Do not open reserved APTOS outcomes. Track aggregate data only.

## Which failure can removing a field reproduce?

Use the original frozen joint models, five seeds and nine policies. Verify the original patient-level results and confusion matrices on 100 DeepDRiD validation patients and both screened EyePACS samples. Keep both eyes together. On DeepDRiD compare both fields against field 1 alone and field 2 alone in each eye. Include left 1 with right 2 and left 2 with right 1 as sensitivity checks. Use single-field attention as in the external study. Keep the same whole-patient quota and rerank separately for each input. Equal referral counts do not imply equal image compute.

The primary diagnostic is the change in patient-only grade-zero recall from two fields to one on DeepDRiD. Average the two same-field policy outcomes with equal weights after routing. Compare that average to EyePACS and its stricter subset. Repeat for direct severity, confidence, full disagreement, eye summaries, the two fixed conflict rules and both standalone graders. Measure grade error and the earlier weighted cost (grade error plus four times severe misses per patient).

For patient-only and direct severity, draw 2,000 bootstrap samples with seed 42, stratifying whole patients by true maximum grade to condition on case mix. Pair fields, policies and training seeds within a cohort. Resample source and target independently. Preserve stable ties and rerank within each draw. Report percentile 95% intervals for the paired field change and the residual target minus single-field source difference. This residual includes all other differences between cohorts.

## Which errors dominate the gap?

Decompose cost and error differences into the field change and changes in grade prevalence and grade-specific losses. Average the two possible orders of substituting proportions and losses between single-field source and target. Report contributions by grade and verify reconstruction. Hold the actual decisions fixed for this accounting. It does not simulate referral under a new prevalence. Repeat on the strict subset.

## What distinguishes the two sources?

Restrict to patients with both true grades zero. At one field per eye, compare field outline, within-field brightness and contrast, and each frozen embedding. Use the red-channel threshold of 25 from the earlier outline audit. Average features across eyes. Compare each source field separately with the same screened EyePACS patients. Fit only diagnostic site classifiers (balanced logistic regression, C=1, standardization within five shuffled stratified patient folds, seed 42). Report mean fold AUROC and a shuffled-site control. Probe again after strict screening. Summarize grade-zero predictions of the two standalone graders before referral and their shared errors. Site separability does not establish which feature causes a wrong grade.
