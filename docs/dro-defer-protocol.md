# Distributionally robust learning to defer

Lock before policy fitting or target scoring. The [previous secondary analysis](risk-defer.md) motivates the **joint risk KD** student. Keep five matched frozen Atto and DINOv3 pairs, whole-patient argmax grading and the previous nested out-of-fold benefit regressions. A referral uses DINOv3 for both eyes. Use one globally ranked queue per seed and site with capacity rounded up. No target labels, cohort membership, teacher outputs or subgroup IDs enter ranking. No target fitting. Keep APTOS outcomes reserved.

## Objective

Use the same 200 DeepDRiD source patients, two single-field simulations and five seeds. Define grade bands by worse reference eye (0, 1–2 and 3–4). Minimize the maximum over the six field-by-band mean final costs, averaging seeds within each group. This is group DRO over arbitrary mixtures of the six observed groups with **fixed source queues**. Reordering after a change in the patient mix is outside that guarantee. Cost counts one per grade error plus four per severe miss.

Reuse the previous cost, overcall and miss benefit scores. Search the previous 81 multiplier pairs and also scale the cost term by 0.5 and 2 to extend the grid. Compare against mean-risk selection on this same grid as an ablation. For both rules retain the previous source constraints relative to patient-only, at least one point lower overcall rate and no increase in miss rate. Minimize summed positive violations first when infeasible. Break DRO ties by pooled cost then smaller sum of normalized weights then smaller overcall weight. Use the same weight tie breaks for mean selection. Report feasibility and all group risks.

## Primary comparison

At 20% compare joint DRO against **joint constrained**. On each site report the maximum of the three band costs after averaging matched seeds. Require the upper paired 95% endpoint of the change in that maximum below zero, upper miss-rate change at most +2 percentage points and no increase in point mean cost on each main site. Use 2,000 paired grade-stratified patient resamples per site, reranking each draw and recomputing each maximum. Condition on fitted models and observed grades. Report changes in overcalls as well. Treat sparse groups descriptively. Secondary analyses cover combined KD, 10/30/40% referral, strict screens, prior methods, expected random referral and standalone graders. No multiplicity adjustment.

## External cohorts

Replay the previous EyePACS and Tianjin screens as development checks. Use [ODIR images](https://huggingface.co/datasets/bumbledeep/odir/tree/dbae310f711abdd1d6429e8aebe344247728c2c4) and [diagnostic keywords](https://github.com/dduwa/ocular-disease-recognition/blob/134da6f8db23bca02a7138f9bd82c1ae310fabb2/dataset/full_df.csv) as a new external proxy evaluation. Inspect metadata for eligibility before fitting. Require matching IDs, filenames, age and sex, both distinct eye files and consistent bilateral metadata. Accept only standalone normal fundus, mild, moderate or severe nonproliferative retinopathy, or proliferative diabetic retinopathy (including severe proliferative) mapped to 0–4, consistent with patient diabetes flag. Exclude mixed and unspecified terms. No absence-based normal labels. These proxies lack independent five-grade adjudication. Selection can change the case mix.

Use existing preprocessing on the distributed images. Screen against all earlier image banks including Tianjin. Drop whole patients for internal exact matches or cross-bank exact or perceptual candidates. Also drop internal perceptual candidates in a strict analysis. Screening cannot establish patient or pretraining independence. Store all individual data locally.
