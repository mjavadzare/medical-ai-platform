# OOD detection and uncertainty transfer protocol

This exploratory study follows [roadmap steps 8–10](research-roadmap.md). Fix the policies before scoring. The earlier studies reused APTOS validation and both external cohorts. The 697 Grouped v2 test images stay reserved. No changes to serving.

## Stage 1. Teacher and detection

Use the previous static DINOv3 CLS source GroupDRO ensemble, five heads sharing one frozen encoder. Reference features are the same 2,229 APTOS and 405 clean IDRiD training rows. Preserve the previous stratified validation halves. Use the 280 calibration rows for thresholds and the other 280 for evaluation. These are image groups with unknown patient linkage.

Compare one minus maximum probability, predictive entropy, negative log-sum-exp energy at temperature one (mean over heads), distance to the tenth nearest L2-normalized training vector and minimum class Mahalanobis distance with shared Ledoit–Wolf covariance. Also report ensemble disagreement. Primary detector is 10-NN. Larger scores trigger review. Use a strict cutoff above the 95th empirical percentile of calibration scores (higher order statistic). Report the realized flag rate, AUROC and the first ROC false positive rate reaching 95% detection. OOD is positive. The latter ROC point is descriptive and never sets the operating threshold.

Keep these tasks separate.

- Unsupported modality. Sample 128 unique row indices without replacement from the PneumoniaMNIST test set using NumPy seed 10. Convert grayscale to RGB and resize from 28 to 224. This is an easy modality and resolution shift.
- Quality. Compare the same APTOS evaluation images after Gaussian blur radius 5. Separately compare the first 60 DDR test rows marked 5 in filename SHA-256 order against gradable screened DDR and against APTOS. Report the fixed APTOS threshold for both comparisons.
- Acquisition shift. Screened Messidor-2 and DDR contain legitimate retinal images. Report separability and the cost of flagging supported images. A high flag rate here is a limitation.

## Stage 2. Transfer

Train a single frozen ConvNeXt V2 Atto encoder with a trainable 128-unit shared head on the same two training sources. Compare matched seeds 10, 20, 30, 40 and 50, always reporting means of individual students. Keep identical optimization, normalization and data orders. Use 30 epochs, batches of 64, AdamW at 0.003 with cosine decay and 0.01 weight decay. Hard targets use inverse square root grade-frequency weights. Compare hard supervision alone, soft distillation, ordinal plus feature matching, and the addition of uncertainty supervision.

Soft distillation averages hard loss and temperature-2 KL to the ensemble at temperature 2 scaled by 4. Add the mean squared error in cumulative probabilities and a training-only cosine projection loss with coefficient 0.2. The final arm adds a sigmoid output matching teacher uncertainty (one minus maximum mean probability) with squared error weight 4. Use that output for referral and also test ordinary confidence on the same model. No external or OOD samples in optimization. Teacher outputs on source training rows are in-sample.

Primary comparison is uncertainty supervision versus soft distillation on screened Messidor-2, repeated on DDR. Evaluate exact error AURC, teacher uncertainty MAE and referral agreement at source cutoffs targeting 80% retention. Also report macro F1, quadratic weighted kappa, calibration, severe undercalls, OOD performance and parameter counts. Keep the top-grade classifier unchanged when switching referral scores. No tuning on target labels and no retrospective model promotion.
