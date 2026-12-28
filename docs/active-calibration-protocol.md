# Active learning for local calibration

Fix the comparison before new scoring. We ask whether 10 or 20 selected labels from a pool of 100 can replace 50 or 100 random labels for 90% LAC sets. Each policy pays for every revealed grade, including its pilot. All 100 pool predictions are available without grades. No target model updates, online evaluation feedback or changes to serving. Keep the 697 APTOS test images reserved.

## Matched data

Reuse the six static five-head ensembles, two screens, two samples, 30 permutations and 100-image calibration pools of the [adaptive benchmark](adaptive-conformal-protocol.md). Screened DINOv3 source GroupDRO is primary. The same 116 Messidor-2 and 115 DDR images per split stay outside acquisition. Unused pool images stay excluded. Replay source LAC, random 10/25/50/100, rolling and ACI with feedback before the next prediction. Online methods require extra labels. Include random 20 as a new equal-cost control. The earlier study already used these images. This is exploratory.

## Acquisition

Use nested query orders for 10, 20, 25 and 50 labels. Random uses pool order. Entropy takes the most uncertain predictions first. Diversity starts with maximum entropy then maximizes the distance to the nearest selected square-root probability vector. Stratified random divides sorted maximum probabilities into five equal groups and cycles through them in pool order within each group.

The primary active heuristic takes a random pilot of one per group. After each query, calculate the empirical 90th percentile of the observed true-grade LAC scores. For group h with m labels, let u = (0.1 + count at or above that percentile)/(m + 1). Query the next random image in the available group maximizing u(1 − u)/(m(m + 1)), a proxy for reduction in variance of the estimated tail fraction. Break ties by earliest remaining pool position. Recompute after each response.

At budget n, use the ceil(0.9(n + 1)) order statistic. For the active rule assign each group one fifth of the mass, distributed equally across queried members, and take the weighted quantile at that rank divided by n. Compare with the plain order statistic on exactly the same queries. This weighting is a heuristic. Adaptive sampling can change the calibration distribution, so ordinary [split conformal](https://arxiv.org/abs/2107.07511) guarantees cannot be presumed. See also [feedback and distribution shift](https://arxiv.org/abs/2405.06627).

## Endpoints

Compare 20 active labels against random 20 and random 50 first. Report paired differences in mean absolute deviation of split coverage from 90% and mean set size. Negative differences favor active on each metric. Include descriptive 10th and 90th percentiles, counts of splits reaching 90%, full sets, singleton acceptance and errors, grade coverage and severe labels acquired. Compare 10 and 20 with both larger budgets. Assess whether absolute deviation and set size are both no larger on average for each cohort. This is a descriptive benchmark without a statistical equivalence claim. Repeated splits overlap. No patient grouping or prospective deployment is inferred.
