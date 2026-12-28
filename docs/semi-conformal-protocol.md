# Semi-supervised conformal prediction protocol

Freeze the design before evaluating new policies. This retrospective follow-up asks whether unlabeled predictions improve 90% LAC sets given a small random labeled sample. The [active study](active-calibration.md) previously exposed both cohorts. Keep the six static five-head ensembles, 30 permutations, two screens and identical evaluation indices. No retraining, serving changes or use of the 697 reserved APTOS test images.

## Samples and budget

Use the first n = 10, 20, 25 or 50 random labels in the 100-image pool. Provide only model probabilities for the other 100 − n images. At n = 20 also repeat with just the first 20 and 40 unlabeled images. Zero unlabeled images recovers the previous random comparator. Do not use evaluation predictions for calibration. Primary analysis uses screened DINOv3 source GroupDRO with 20 labels and 80 unlabeled predictions. Replay the earlier source, random, active and online policies on the same evaluation images. Online policies receive additional labels.

## Thresholds

For M total calibration images use rank r = ceil(0.90 × (M + 1)). Include every grade whose LAC score (1 minus its probability) is at most the cutoff. Keep ties and empty sets. Leave imputed scores above one unchanged. They imply all grades when the threshold exceeds one.

- **SemiCP** follows [Zhou et al., equation 3 and algorithm 1](https://arxiv.org/pdf/2505.21147). Match each unlabeled top-class score to its nearest labeled top-class score. Add that donor's true minus top-class score to the unlabeled score. Break ties by labeled pool order and pool the estimates with observed scores.
- **Five neighbors** is our sensitivity analysis. Each unlabeled image contributes five corrected scores of weight 1/5. Each observed score retains weight one. Use the original rank r.
- **Hard pseudo-labels** use the top grade as truth for every unlabeled image. This is a negative control.
- **Soft correction** is an exploratory estimator inspired by [prediction-powered inference](https://arxiv.org/abs/2301.09633). Average the model-implied score CDF over the entire pool and add the labeled mean of observed minus model-implied CDF. Use the first score at which the running maximum of this estimate reaches r/M. Combine tied scores before checking. This is a point estimate with no confidence bound.
- **Rank control** uses labeled scores alone at the same r/M quantile. It separates the effect of changing the rank fraction from imputing scores.

## Comparisons

Primary contrasts compare SemiCP against random 20 and random 50. Include active 20, random 100 and the rank control. Report paired changes in mean absolute split coverage error relative to 90%, shortfall below 90%, and mean set size. Smaller is better for each. Show 10th and 90th percentiles of paired differences. Assess whether both absolute gap and size are no larger on average, checking shortfall separately. Also report pooled coverage, splits reaching target, grade-specific coverage, empty and full sets, singleton retention and retained errors. Prespecify no winners or tuning. Splits overlap and patient linkage is unknown. Imputed scores are dependent on the labeled sample. Treat results as empirical comparisons without guaranteed coverage, independent replications or clinical claims.
