# When should a compact retinal grader defer?

**Learning when to call a larger model reduced average weighted error relative to low-confidence referral on both external samples.** On the primary Messidor-2 comparison the paired interval included zero. On DDR, the learned router reduced severe undercalls from 50 to 42 per seed on average. A simpler rule based on the student's probability of grades 3–4 reached 39. These are retrospective experiments with a second model. There are no human review outcomes.

[Locked protocol](severity-defer-protocol.md) · [Source folds](../reports/defer/folds.json) · [Risk models](../reports/defer/routers.json) · [588 evaluation rows](../reports/defer/runs.csv) · [Paired analysis](../reports/defer/comparison.json) · [Capacity analysis](../reports/defer/capacity.json)

## How the decision works

The original soft KD student produces a grade for every image. A router predicts the cost of that grade and the cost of the DINOv3 ensemble's grade using only the student's probability vector and features derived from it. The largest predicted cost reductions get priority. The teacher's grade replaces the student's on those images. Teacher outputs are available offline for evaluation and are excluded from routing features.

A correct prediction costs zero. A prediction below 3 for a true grade 3 or 4 costs five. Every other wrong grade costs one. These are experimental units with no clinical or monetary interpretation. The **system cost** is (all wrong grades + 4 × severe undercalls) divided by the full cohort size. The earlier [OOF comparison](oof-distillation.md) counted only retained student errors. Here errors made after referral count too.

For each of five seeds, four logistic regressions estimate any error and severe undercall separately for the student and teacher. The estimated cost for each model is its estimated error probability plus four times its estimated undercall probability. A student prediction of grade 3 or 4 cannot be an undercall under this definition. The student undercall regression trains only on lower predictions. The separate regressions do not enforce joint probability consistency. The **direct severity score** uses one minus maximum probability plus four times the probability mass on grades 3–4 when the predicted grade is below 3. It needs no trained router.

The labels for fitting the routers come from 2,634 source rows. For each of five grouped folds we refit five teacher heads on the complement, verified exact held-out logits against the previous archive, then used those same heads to generate soft targets on the complement. We normalized student inputs there and fitted five soft KD students. Only held-out outputs supplied router features and error labels. The original full-source models were kept fixed for evaluation. All 183 historical rows were replayed before writing the new comparison.

## Fixed workload

We retained the lowest-scoring 172 images per external cohort, referring 44 of 216 Messidor-2 images and 43 of 215 DDR images. Except for the standalone rows, every policy uses the same fallback. Historic policies retain their own students. All new routing strategies use the same soft KD student. M and D denote Messidor-2 and DDR. Errors and severe undercalls are counts over the entire system, averaged over five matched seeds. The teacher alone is one ensemble. There were 13 severe images in M and 92 in D. All costs in this table use the same five-unit penalty, including when routing weights differ.

| Policy | M errors | M undercalls | M cost | D errors | D undercalls | D cost |
|---|---:|---:|---:|---:|---:|---:|
| Soft KD alone | 84.8 | 3.2 | 0.4519 | 141.6 | 51.8 | 1.6223 |
| Teacher alone | 77.0 | 1.0 | 0.3750 | 140.0 | 46.0 | 1.5070 |
| Hard labels | 80.4 | 3.2 | 0.4315 | 142.6 | 50.4 | 1.6009 |
| Soft KD confidence | 80.4 | 2.2 | 0.4130 | 142.2 | 50.0 | 1.5916 |
| Ordinal + features | 79.4 | 2.6 | 0.4157 | 141.0 | 49.0 | 1.5674 |
| Original uncertainty | 79.0 | 2.0 | 0.4028 | 140.6 | 50.2 | 1.5879 |
| OOF uncertainty | 80.8 | 2.6 | 0.4222 | 142.0 | 53.0 | 1.6465 |
| OOF grades | 79.6 | 1.8 | 0.4019 | 139.4 | 48.6 | 1.5526 |
| Both OOF | 83.0 | 2.4 | 0.4287 | 141.4 | 51.2 | 1.6102 |
| OOF soft KD | 78.4 | 2.4 | 0.4074 | 140.2 | 49.8 | 1.5786 |
| Learned student error | 74.8 | 1.2 | 0.3685 | 147.6 | 58.8 | 1.7805 |
| Learned student cost | 73.2 | 1.0 | 0.3574 | 140.6 | 47.2 | 1.5321 |
| Learned error reduction | 75.4 | 3.0 | 0.4046 | 147.8 | 59.2 | 1.7888 |
| Learned reduction, weight 2 | 73.6 | 1.2 | 0.3630 | 141.4 | 49.6 | 1.5805 |
| Learned reduction, weight 5 | 76.6 | 1.2 | 0.3769 | 137.2 | 42.0 | 1.4195 |
| Learned reduction, weight 10 | 77.2 | 1.2 | 0.3796 | 135.8 | 39.2 | 1.3609 |
| Direct severity score | 75.4 | 1.0 | 0.3676 | 135.0 | 39.0 | 1.3535 |

### Primary result and tradeoffs

- **Messidor-2.** Learned cost reduction at weight 5 versus soft KD confidence changed cost by −0.0361 units per image (95% paired interval −0.0852 to +0.0028). Four seeds improved and one tied. The fallback corrected 11.6 errors and introduced 3.4, compared with 12.4 and 8.0 under confidence. Among the 172 retained images alone, wrong grades increased from 61.0 to 64.2. The system gained mainly because fewer correct grades were overwritten.
- **DDR.** Cost changed by −0.1721 (−0.2949 to −0.0809), improving in all five seeds. The teacher corrected 12.0 severe undercalls and introduced 2.2, compared with 6.6 and 4.8 under confidence. The learned policy left 27.0 undercalls with the student and 15.0 after delegation. The direct rule left 17.8 with the student and 21.2 after delegation.
- **APTOS evaluation half.** Cost changed by −0.0314 (−0.0879 to +0.0143). Severe undercalls fell from 12.4 to 8.8, while total errors rose from 60.6 to 66.2. Weighting choices matter.
- **Penalty sensitivity.** Keeping the primary router fixed and scoring undercalls at 2 and 10 units gave costs of 0.3602 and 0.4046 on Messidor-2 versus 0.3824 and 0.4639 for confidence. On DDR the corresponding pairs were 0.8335 and 2.3963 versus 0.8940 and 2.7544. The table separately varies the penalty used for routing.

## Workload sensitivity

![System cost as referral capacity changes across three cohorts](../reports/defer/capacity.png)

The 20% experiment uses a whole batch and fills the budget even if predicted benefit is negative. With separate score thresholds set on the 280 APTOS calibration images, the learned router referred only 13.6 of 216 and 24.2 of 215 images on average. Confidence referred 64.6 and 61.0 respectively. The transferred thresholds produced costs of 0.3981 versus 0.4056 on Messidor-2 and 1.4233 versus 1.5581 on DDR. These workloads differ substantially.

After observing the results we checked 21 budgets. On DDR the direct rule had lower observed cost than learned reduction at 20%, but higher cost at 10% and 40%. At 20%, the exploratory paired difference for direct minus learned was −0.0660 (−0.1181 to +0.0047) on DDR and −0.0093 (−0.0361 to +0.0167) on Messidor-2. Both intervals include zero. No budget or model has been chosen for deployment.

## Limits and reproduction

Intervals use 2,000 paired bootstrap samples of images with reranking in each draw and averaging over the five matched seeds. They condition on the fitted models. Patient linkage is unknown. These small screened samples have been reused and secondary comparisons are unadjusted. An independent evaluation should predefine the workload, comparator and severity costs. Assessing human deferral would require actual independent reviewer decisions. The 697 APTOS test images remain reserved. Serving is unchanged.

Complete the [OOF setup](oof-distillation.md#interpretation-and-reproducibility) first with the same local features, checkpoints and split. Run from the repository root.

```bash
python -m modules.diabetic_retinopathy.training.defer_folds
python -m modules.diabetic_retinopathy.training.defer
python -m modules.diabetic_retinopathy.evaluation.compare_defer
python -m modules.diabetic_retinopathy.evaluation.defer_capacity
python -m modules.diabetic_retinopathy.evaluation.plot_defer
python -m pytest -q
```

The chart needs only the aggregate capacity JSON. See [data sources and screening](multisource.md#data-and-controls) for provenance. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
