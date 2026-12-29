# Disagreement-aware learning to defer

Lock the design before fitting. Start from [hierarchical consistency](hierarchy.md) at 8279d79. Keep its original joint heads, independent argmax decisions and stable ranking. Delegate the top 20 of 100 DeepDRiD patients, replacing both eye grades and the patient grade with predictions from the same seed's DINOv3 model (80 fields). Only ConvNeXt V2 Atto outputs are available to the router. This simulates a batch queue with a second model. The 100 validation patients are reused for exploratory evaluation. Leave the reserved APTOS test and serving code untouched.

## Primary comparison

Compare the full learned score against the previous direct severity priority. Primary outcome is mean patient cost, one unit for an incorrect maximum grade plus four for a true grade 3–4 predicted below 3. Compare severe misses, overcalls, patient error, eye and patient MAE, grade and boundary conflicts as secondary outcomes. Estimate new minus control with 2,000 paired whole-patient bootstrap samples (seed 42), reranking within each draw, keeping ties stable and averaging the same five training seeds. Intervals condition on fitted models. Repeat against the learned eye summary ablation. Count severe misses repaired and introduced by switching models and referrals with a pre-existing boundary conflict.

## Training and ablations

Split the 200 screened training patients into five folds stratified by maximum grade, shuffled with seed 42. Keep all four fields together. Cross-fit the two original joint architectures using only the fold complement for normalization and fitting, with frozen encoders and the original five seeds and schedule. Fit one ridge model per seed and feature set to the out-of-fold cost of Atto minus that of DINOv3. Standardize on training predictions only, with an intercept and fixed penalty 50 on the sum of squared errors. Rank even negative predicted gains to match capacity. At evaluation use the previous full-training checkpoints.

- Patient only. Use probabilities, predicted grade, severe mass, uncertainty and direct priority.
- Eye summaries. Add symmetric summaries of the two eyes, including maximum predicted grade, severe mass and uncertainty.
- Full. Add directional grade and severe-mass gaps, absolute gaps, two boundary conflict indicators and a cumulative probability distance between the patient and the implied maximum under independent eyes.
- Fixed rules. Replay confidence and direct referral. Also prioritize boundary conflicts first, or only conflicts where an eye predicts severe and the patient head does not. Break ties within each group by direct priority.

The full versus eye-summary contrast tests the added discrepancy features in this linear model. Also report both standalone heads and earlier consistency results. No tuning on validation outcomes or selection of the best seed.
