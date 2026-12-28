# Uncertainty learning and selective prediction protocol

Fixed before fitting selectors and scoring them on the [previously studied targets](test-time-adaptation.md). These analyses are exploratory. Do not change the API or use any of the 697 reserved APTOS test images.

## What is learned

Use the six matched models from the previous experiment, each static and with each of the four existing online updates. Retain the existing predict-before-update procedure, batch size, resets and five shuffled orders. Static needs one pass. Use the mean of the five training seeds' probabilities for a single five-grade decision per image and order. Also reproduce the prior individual-head macro F1 to distinguish ensembling from selection.

Split the 560 primary APTOS validation images 50/50 by grade-stratified random assignment (seed 10), checking group disjointness. These images have been used in earlier studies. Use one half to train a separate regularized logistic predictor of incorrect ensemble argmax for each model and update. Use standardized features from mean grade probabilities, one minus maximum probability, predictive entropy, one minus the top-two probability gap, entropy of the mean minus mean entropy, and expected absolute distance from the predicted grade. Use C = 1 and total training weight one per image across orders. No hyperparameter search. Compare the learned predictor against each of the four individual uncertainty measures. Neither the classifier nor the selectors fit on external examples.

On the other half, freeze thresholds to retain at most 50%, 70%, 80% or 90% of predictions pooled over orders. Reset online updates between halves. Use strict less-than and exclude ties at the first disallowed score. Lock coefficients and thresholds before external scoring. Report actual retention with the same thresholds separately on Messidor-2 (350 images) and grade-balanced DDR (250 images). No target quantiles for the transferred policy.

## Outcomes

Primary comparison is learned minus one-minus-maximum-probability area under the risk–coverage curve (AURC) for static DINOv3 source GroupDRO on Messidor-2. Lower is better. Risk is exact-grade error among retained images. Use the mean of cumulative risks over every nonzero retained count, averaging over permutations of ties. Random retention has expected risk equal to full error. Also report retrospective risk at the same coverage levels, distinct from transferred thresholds. Describe other contrasts, with a paired 95% percentile interval for the primary contrast on each target using 1,000 grade-stratified image bootstrap samples (seed 10). Intervals condition on fitted models, source split and case mix. They omit patient clustering, prior exposure to the cohorts and multiple testing.

Track error discrimination, error probability calibration for the learned and confidence models, achieved coverage, errors referred, retained grade MAE, retained predictions below grade 3 among true grades 3–4, and referral counts by grade. A referral is a simulated abstention. Its eventual outcome is unknown. Undefined conditional risks at zero coverage must remain undefined. Average ranking metrics across orders. Pool decision counts across orders for ratios and show mean counts per order. Highlight the nominal 80% operating point and sensitivity to removing perceptual candidates on the primary model.
