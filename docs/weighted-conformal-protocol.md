# Weighted conformal prediction under distribution shift

Freeze these choices before computing weighted results. The earlier studies already exposed both target cohorts. This is a retrospective test of calibration transfer with **zero target grades**. Keep the six five-head ensembles, 697 reserved APTOS test images and serving configuration unchanged.

## Data and controls

Use the [previous APTOS split](conformal-protocol.md). Fit a domain classifier on the 280 source fit groups and an unlabeled target prefix. Use only the disjoint 280 source calibration groups for true-grade LAC scores. Retain the [previous permutations](adaptive-conformal-protocol.md), seeds 100–129, with a 100-image target pool and identical evaluation indices. Use nested prefixes of 20, 50 and 100. Keep remaining pool rows outside evaluation. No target evaluation examples enter domain fitting. Only the current query contributes its test weight. Use target grades solely for evaluation of weighted methods. Replay earlier controls separately on the same images.

The primary comparison is static DINOv3 source GroupDRO on screened Messidor-2 and DDR using all 100 unlabeled predictions. Include both complete cohorts and the other five models as sensitivity analyses. Compare with APTOS alone, random 20/50/100, active 20, SemiCP 20 + 80 and immediate ACI. The last five labeled strategies have different costs, and ACI also receives evaluation feedback.

## Estimation and prediction

Follow [Tibshirani et al., weighted split conformal prediction](https://arxiv.org/abs/1904.06019). Fit a class-balanced L2 logistic classifier (C = 0.1) after standardizing on the domain training rows. Use the five ensemble probabilities as the primary representation and the frozen head input as a sensitivity analysis. Exponentiate the log odds of target membership. Bound log odds at ±40 for numerical stability. Compare these weights with a version clipped to [0.1, 10] for calibration and query alike. Use no target grades to choose representations, clipping or regularization.

For each query append its weight at positive infinity to the weighted distribution of source calibration scores. Select the first score with at least 90% cumulative mass, including ties. If the finite mass is insufficient return all five grades. Verify that unit weights reproduce source LAC. Report the calibration effective sample size (sum of weights squared divided by sum of squared weights), largest normalized calibration weight, test mass, infinite threshold frequency, all-grade frequency and held-out domain AUROC. AUROC uses the calibration and evaluation features after fitting. It measures separability, not density ratio accuracy.

## Outcomes

Report paired coverage changes, absolute distance from 90% within each split, one-sided shortfall and mean set size. Report target attainment, singleton acceptance, retained error and per-grade coverage. Use means and 10th–90th percentiles for paired differences, without treating overlapping splits as independent. Examine whether absolute gap and shortfall both fall and how set size changes. Separately count cases with no increase in size. No winner selection on the target cohorts.

Known ratios, overlap and stability of the conditional grade distribution in the chosen representation are unverified. Subsampling by grade, prior source selection, repeat patients, limited overlap, ratio estimation and clipping limit interpretation. There is no claim of distribution-free coverage in this benchmark.
