# Label-efficient adaptation protocol

Frozen before running the curves. This follows the [representation study](representation.md). These sites have already informed the research question. Treat all results as retrospective.

## Estimand and split

Predict worse-eye grade zero versus any higher grade from frozen bilateral patient means, separately for ConvNeXt V2 Atto and DINOv3. Use the existing DeepDRiD 200 training patients with separate heads per field. Reuse the five binary-stratified patient folds (seed 42) on EyePACS, Tianjin and ODIR, plus each strict screen as a separate sensitivity analysis. ODIR grades are keyword proxies. Keep each test fold out of all fitting including standardization and covariance estimation.

For each fold and each of ten repeats, permute the training patients once with NumPy default_rng([42, fold, repeat]) using zero-based indices. Share nested prefixes of 10, 25, 50, 100 and 200 patients across methods and encoders. Skip sizes that exceed any training fold. Retain single-class draws, log them and use source scores for methods requiring both target classes. Joint fitting still uses the prefix. Budgets count target patients per fit. Cross-validation uses labels for splitting and evaluation across the entire cohort.

## Fixed methods

- Zero-shot averages two source logits. Full local uses all remaining patients in each fold as a reference. Reproduce the earlier fold AUROCs for both.
- Linear fits the prior standardized class-balanced logistic probe with C = 0.01 on the prefix. Prototype uses the nearer class mean in prefix-standardized Euclidean space.
- Anchored fits a class-balanced logistic residual around each frozen source head in its source coordinates. Penalize both slope and intercept changes by squared norm divided by 2C. Use the same C.
- CORAL uses only prefix features, centers them in source-standardized coordinates, whitens target and recolors to source. Shrink both sample covariances halfway toward identity. The budget axis measures unlabeled access for this arm.
- Joint refits the same logistic probe on each source field pooled with the target prefix, one row per patient per fit. Average field logits for all two-head methods.

## Reporting

Primary contrast at each main site is anchored DINOv3 with 50 labels minus zero-shot DINOv3. Average within-fold grade-zero AUROC equally across five folds and ten repeats. Use 2,000 paired patient bootstrap draws within fold and grade with identical draws across arms and repeats. Report percentile 95% intervals conditional on fitted scores and folds, without multiplicity adjustment. Describe repeat variability separately as sample SD across ten fold means. All remaining comparisons are exploratory.

Report pooled grade-zero recall, false zero among nonzero grades and severe-to-zero among grades 3–4 at score >= 0 with patient denominators. Repeats add no independent patients. These binary operating points have no target threshold tuning or safety guarantees. Keep earlier five-grade system results separate. No encoder updates, target-based model selection or promotion to deployment.
