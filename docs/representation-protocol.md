# Frozen representation diagnostics

Freeze before scoring. The [grade-zero study](grade-zero.md) found weak external zero-versus-rest ranking. Use its screened bilateral records, first and second DeepDRiD fields separately and both external screens. Average eyes within patient for each frozen encoder. Use the higher eye grade. No encoder updates, inference changes or APTOS test outcomes. Within-site fitting is exploratory and uses target labels. All three external cohorts have already informed research.

## Linear probes

The primary contrast is within-site minus DeepDRiD-trained AUROC for grade 0 versus grades 1–4, separately for each encoder and main site. Standardize within training data, then fit balanced logistic regression with L2 regularization and C = 0.01. Average the two source field logits for external patients. Estimate DeepDRiD validation AUROC on each corresponding field and average. Use five patient folds stratified by zero status with seed 42. Evaluate both rules on the same held-out patients. Average fold AUROCs. Use 2,000 paired bootstrap draws stratified by fold and reference grade, conditioning on fitted scores and partitions. Show split sensitivity at seeds 10, 20, 30, 40 and 50, and strict screen results.

On the main screens, repeat each training comparison with 50 zeros and 100 nonzeros per training set, five draws per fold. Hold the test fold fixed. Also shuffle local training labels as a negative control. Compare descriptively with the previous standalone heads and centroid directions. These use different score definitions. No choice of a model or threshold based on the outcomes.

## Site and feature structure

Classify DeepDRiD training versus each target from 50 grade-zero patients per site, averaging five-fold held-out AUROC over ten samples and two source fields. Include a training-label shuffle. Measure RBF MMD squared (unbiased, squared bandwidth equal to the median off-diagonal squared distance among source zeros) and CORAL (squared Frobenius covariance gap divided by four times squared width). Compare two disjoint samples of 25 source zeros against the same first sample and 25 target zeros over 20 repeats. Standardize distances using only the 200 source training patients per field. These scales are encoder-specific.

Compare effective rank (exponential entropy of centered singular values), first component variance share and debiased linear CKA on 100 matched patient rows per cohort over ten draws. Use raw features after centering. CKA pairs Atto and DINOv3 on the same patients within each cohort. Include a shuffled correspondence control. Never match unrelated patients across datasets. Compare DeepDRiD training and validation with each site. Check strict screens separately. Neither high site predictability nor reduced effective rank alone diagnoses collapse.

## Visualization

Fit a separate unsupervised two-dimensional UMAP per encoder with 15 neighbors, minimum distance 0.1, Euclidean distance and seed 42. Use 200 random patients per main cohort including DeepDRiD training field one. Standardize the pooled display sample for visualization only. Color the identical projection by cohort and worse-eye grade. Publish aggregate metrics and rendered figures only. No patient identifiers, individual embeddings or coordinates.
