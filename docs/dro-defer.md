# Distributionally robust learning to defer

**Keep the previous risk-constrained router as a reference.** At 20% referral, optimizing for the worst group reduced observed severe-group cost on ODIR and EyePACS with joint risk KD. It increased mean cost and severe overcalls on all three main cohorts. None met all [prespecified criteria](dro-defer-protocol.md). On ODIR, even the earlier patient-only rule had lower worst-group cost than group DRO.

[Protocol before fitting](https://github.com/mjavadzare/medical-ai-platform/commit/6335520) · [Frozen weights](../reports/dro_defer/policies.json) · [Screening audit](../reports/dro_defer/audit.json) · [Paired comparisons](../reports/dro_defer/comparison.json) · [2,400 per-seed results](../reports/dro_defer/runs.csv)

## Primary test

We compared the same joint risk KD Atto and DINOv3 models under group DRO and the [previous risk-constrained rule](risk-defer.md). Both send the highest-ranked 20% of patients, rounded up, to DINOv3 for the whole decision. The reference is the higher eye grade. Each incorrect grade costs one unit and each missed severe case adds four. A miss means predicting below 3 for grades 3–4. An overcall means predicting 3–4 for grades 0–2.

The worst group is the maximum of the mean costs for grade 0, grades 1–2 and grades 3–4, after averaging five matched seeds. The severe group had the highest cost for both policies on each main site. We required the upper 95% endpoint for the change in worst cost to be below zero, the upper miss-rate change to be at most +2 percentage points and the point estimate of mean cost to stay level or decrease on every main cohort.

| Group DRO minus constrained | EyePACS | Tianjin | ODIR proxy |
|---|---:|---:|---:|
| Patients / severe / referred | 2,288 / 121 / 458 | 500 / 7 / 100 | 1,485 / 82 / 297 |
| Worst cost change | −0.0165 (−0.0413 to 0) | 0 (0 to 0) | −0.0561 (−0.1146 to −0.0122) |
| Mean cost change | +0.0054 (+0.0030 to +0.0082) | +0.0044 (−0.0036 to +0.0120) | +0.0008 (−0.0038 to +0.0043) |
| Miss rate change, percentage points | −0.33 (−0.83 to 0) | 0 (0 to 0) | −1.22 (−2.44 to −0.24) |
| Overcall rate change, percentage points | +1.70 (+1.44 to +1.98) | +0.85 (+0.45 to +1.38) | +1.11 (+0.86 to +1.47) |
| Misses, prior → DRO | 22.4 → 22.0 | 4.0 → 4.0 | 21.8 → 20.8 |
| Overcalls, prior → DRO | 470.8 → 507.6 | 36.0 → 40.2 | 189.8 → 205.4 |

![Paired changes in worst and mean patient costs, severe misses and overcalls](../reports/dro_defer/differences.png)

On ODIR, one fewer severe miss on average came with 15.6 more overcalls. The mean cost interval includes zero. Its positive point estimate still failed the prespecified mean limit. On EyePACS the mean cost increase was clearer. The seven severe Tianjin observations cannot support a safety conclusion, even with identical observed severe outcomes.

The exact-grade error rates under joint DRO were 74.50%, 73.48% and 73.49% respectively. These high error rates make improving grading transfer a higher priority than further referral tuning. This retrospective model-to-model exercise did not evaluate human referrals or clinical utility.

## Equal workload comparisons

Each site has two cost columns. Lower values are better in both. Expanded mean minimizes pooled cost on the same grid as DRO. Uniform uses the maximum of the band expectations for random assignment at the same capacity. Cost regression uses only predicted cost benefit. We reproduced all 1,280 earlier result rows exactly.

| Student / policy at 20% | EyePACS mean | Worst | Tianjin mean | Worst | ODIR mean | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Original / patient-only | 0.8845 | 2.0033 | 0.8044 | 3.4571 | 0.8117 | 1.5537 |
| Encoder-specific / patient-only | 0.8330 | 1.6793 | 0.8176 | 3.3429 | 0.8110 | 1.5927 |
| Consensus KD / patient-only | 0.7868 | 1.2909 | 0.7844 | 3.1429 | 0.7947 | 1.4195 |
| Combined KD / patient-only | 0.7891 | 1.2645 | 0.7760 | 3.1429 | 0.7881 | 1.3756 |
| Combined KD / direct severity | 0.7927 | 1.2397 | 0.7672 | 3.1714 | 0.7908 | 1.3829 |
| Combined KD / low confidence | 0.7931 | 1.4281 | 0.7644 | 3.4000 | 0.7989 | 1.6659 |
| Combined KD / uniform expectation | 0.7995 | 1.5443 | 0.7610 | 3.2286 | 0.8006 | 1.6878 |
| Combined KD / cost regression | 0.7811 | 1.2198 | 0.7548 | 3.1714 | 0.7869 | 1.3927 |
| Combined KD / risk-constrained | 0.7811 | 1.2463 | 0.7504 | 3.1714 | 0.7871 | 1.4171 |
| Combined KD / expanded mean | 0.7811 | 1.2463 | 0.7504 | 3.1714 | 0.7871 | 1.4171 |
| Combined KD / group DRO | 0.7830 | 1.2628 | 0.7584 | 3.1429 | 0.7896 | 1.4317 |
| Joint risk KD / patient-only | 0.7878 | 1.3074 | 0.7776 | 3.2000 | 0.7918 | 1.4244 |
| Joint risk KD / direct severity | 0.7913 | 1.2727 | 0.7696 | 3.2000 | 0.7934 | 1.4707 |
| Joint risk KD / low confidence | 0.7912 | 1.4545 | 0.7636 | 3.3143 | 0.7989 | 1.6951 |
| Joint risk KD / uniform expectation | 0.8011 | 1.6104 | 0.7613 | 3.2514 | 0.8040 | 1.7483 |
| Joint risk KD / cost regression | 0.7808 | 1.2661 | 0.7576 | 3.2000 | 0.7886 | 1.4439 |
| Joint risk KD / risk-constrained | 0.7781 | 1.2826 | 0.7624 | 3.2000 | 0.7902 | 1.5049 |
| Joint risk KD / expanded mean | 0.7780 | 1.2826 | 0.7620 | 3.2000 | 0.7899 | 1.5049 |
| Joint risk KD / group DRO | 0.7835 | 1.2661 | 0.7668 | 3.2000 | 0.7910 | 1.4488 |

The expanded mean control matched the old joint worst costs while slightly reducing mean cost. With the combined student, the DRO route increased worst cost on EyePACS and ODIR. Neither student showed a consistent advantage across sites.

## Referral capacity

Joint risk KD with group DRO, with standalone Atto and DINOv3 as endpoints. These secondary results do not change the 20% decision.

| Referred | EyePACS mean | Worst | Tianjin mean | Worst | ODIR mean | Worst |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0.7892 | 1.4182 | 0.8444 | 3.2000 | 0.7992 | 1.6537 |
| 10% | 0.7851 | 1.2744 | 0.8076 | 3.2000 | 0.7941 | 1.4902 |
| 20% | 0.7835 | 1.2661 | 0.7668 | 3.2000 | 0.7910 | 1.4488 |
| 30% | 0.7781 | 1.2942 | 0.7128 | 3.1714 | 0.7856 | 1.4659 |
| 40% | 0.7850 | 1.3355 | 0.6720 | 3.1714 | 0.7884 | 1.4707 |
| 100% | 0.8490 | 2.3785 | 0.4288 | 3.4571 | 0.8234 | 2.1268 |

## Training and uncertainty

We reused the [nested out-of-fold predictions](risk-defer.md) of the frozen study on 200 DeepDRiD patients. Two field simulations crossed with three bands (51, 85 and 64 patients) give six source groups. Each policy ranks patients globally per seed and field using three Atto-based benefit regressions. The score adds predicted cost reduction to weighted reductions in overcalls and misses. No group ID, reference grade or DINOv3 prediction enters that queue.

We evaluated 115 distinct normalized weight pairs. The new objective minimizes the maximum of the six seed-averaged post-referral costs, equivalent to the worst mixture of the six fixed group risks. A changed population can alter the queue itself, so this objective gives no target performance guarantee. We kept the original source constraints against patient-only routing. At 20%, 13 pairs were feasible for joint KD. DRO chose weights (4, 8) versus the previous (2, 0.25) and expanded mean (2, 0.125). Source worst cost fell from 1.1031 to 1.0781 while mean cost rose from 0.5340 to 0.5375. At 10% neither student had a feasible pair. We report the minimum-violation rules.

For each comparison we used 2,000 paired patient resamples stratified by observed grade, reranked referrals, averaged each band across matched seeds and recomputed the maximum for each policy in each draw. Intervals condition on fitted models and observed grade counts. Strict subsets overlap the main cohorts. The change in worst cost on strict EyePACS was −0.0159 (−0.0476 to 0), on strict Tianjin 0 (one severe patient) and on strict ODIR −0.0295 (−0.0852 to 0). No strict comparison passed. Secondary contrasts are exploratory without multiplicity correction.

## New external data

We paired [ODIR photographs](https://huggingface.co/datasets/bumbledeep/odir/tree/dbae310f711abdd1d6429e8aebe344247728c2c4) with the [bilateral keyword file](https://github.com/dduwa/ocular-disease-recognition/blob/134da6f8db23bca02a7138f9bd82c1ae310fabb2/dataset/full_df.csv). All 6,392 filenames, IDs, ages and sex fields matched. Of 3,358 IDs, 3,034 had both photographs. Only 1,678 met the [explicit label rules](../modules/diabetic_retinopathy/evaluation/odir.py). Requiring standalone terms excludes mixed diagnoses and can change the case mix. Grades are text-derived proxies without independent five-grade adjudication.

We found no exact image matches under the existing preprocessing. Removing patients with any cross-bank perceptual candidate left 1,485 patients, including 82 severe. Removing internal candidates as well left 1,086 including 61 severe. Similar hashes alone cannot establish duplication. The screen covers the historical banks in the audit and cannot rule out patient or pretraining overlap. ODIR was new to this study. EyePACS and Tianjin had informed the design. No target fitting or calibration was performed. The reserved APTOS outcomes and application remain unchanged.

**Exploratory follow-up on the preceding study.** We also checked its joint constrained versus patient-only result on ODIR after the primary evaluation. Overcalls fell by 1.27 percentage points (−1.68 to −0.86), but the miss rate increased by 1.71 points (−0.24 to +3.90). The upper endpoint exceeded the prior two-point limit. That finding also failed to replicate on the strict subset.

## Reproduce

Complete the [previous study](risk-defer.md#reproduce) including the external dependencies. The ODIR command downloads pinned inputs if missing and verifies both digests. Keep all individual files and feature caches local.

```bash
python -m modules.diabetic_retinopathy.training.dro_defer
python -m modules.diabetic_retinopathy.evaluation.odir --download
python -m modules.diabetic_retinopathy.evaluation.compare_dro_defer
python -m modules.diabetic_retinopathy.evaluation.plot_dro_defer
python -m pytest -q
```
