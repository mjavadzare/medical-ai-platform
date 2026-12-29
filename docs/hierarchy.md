# Can eye and patient predictions agree more often without missing severe cases?

**The primary consistency loss reduced observed disagreements from 7 to 6 per 100 patients. The change was inconclusive, and severe undercalls rose from 6.0 to 7.2 among 30 severe patients.** Keep the previous joint model with direct severity referral as the research reference. No new model was deployed.

[Locked protocol](hierarchy-protocol.md) · [Training audit](../reports/hierarchy/training.json) · [170 evaluation rows](../reports/hierarchy/runs.csv) · [Paired comparisons](../reports/hierarchy/comparison.json) · [Decision transitions](../reports/hierarchy/transitions.json)

![Comparison of decision conflicts, agreement on the wrong severity and severe undercalls across eight configurations](../reports/hierarchy/comparison.png)

## Primary comparison

The patient label in this cohort equals the higher of the two true eye grades. A conflict occurs when the patient head predicts a grade of 3 or 4 and both predicted eye grades are below 3, or the reverse. This is a patient-level measure. Both outputs can agree while misclassifying severity.

We compared the [previous joint model](multiview.md) against the same architecture with an added loss on the probability mass of consistent predictions, weighted by 0.5. The compact Atto model selected 20 whole patients for DINOv3 using the existing direct severity priority. Each model used its own rankings. We left the three grade decisions unconstrained for this comparison.

- **Severity disagreement** changed by −1.0 percentage point (paired 95% interval −4.0 to +1.2). Four seeds improved and one worsened. Any grade disagreement decreased from 23.0 to 21.6 per 100.
- **Patient grading** MAE changed by +0.016 grades (−0.028 to +0.070). The mean count of severe undercalls changed by +1.2 per 100 patients (−1.0 to +3.0). Overcalls fell from 5.8 to 5.0. Weighted cost increased by 0.064 per patient (−0.040 to +0.148).
- **Eye grading** MAE increased from 0.506 to 0.528. Severe undercalls rose from 14.2 to 16.2 among 44 severe eyes. For the 45 patients with unequal true eye grades, patient MAE rose from 0.489 to 0.556 and patient undercalls rose from 5.6 to 6.8.
- **Referral changes** mattered. On average 5.4 of 20 referral slots changed hands. Keeping the original assignments, the new heads produced 6.4 conflicts, 6.6 severe undercalls and MAE 0.346. This is a secondary diagnostic.

## Same referral workload

All rows use direct referral of 20 patients, each with four images. Counts average five matched seeds. Conflicts refer to the grade 3 boundary, disagreements cover any difference between the higher eye grade and patient grade, and both wrong counts agreements on the incorrect side of the boundary. Misses are grades 3–4 predicted below 3. Overcalls are the reverse. The experimental cost is (wrong patient grades + 4 × misses) / 100.

| Policy | Conflicts | Disagreements | Both wrong | Patient MAE | Grade error | Misses | Overcalls | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous joint | 7.0 | 23.0 | 8.2 | 0.352 | 29.0% | 6.0 | 5.8 | 0.530 |
| Mass 0.5 (primary) | 6.0 | 21.6 | 9.4 | 0.368 | 30.6% | 7.2 | 5.0 | 0.594 |
| Mass 0.1 | 6.8 | 23.0 | 8.4 | 0.356 | 29.4% | 6.2 | 6.0 | 0.542 |
| Mass 1.0 | 6.0 | 19.8 | 8.8 | 0.366 | 29.8% | 6.2 | 4.6 | 0.546 |
| CDF product | 7.6 | 23.8 | 8.4 | 0.370 | 29.6% | 6.2 | 5.6 | 0.544 |
| CDF bounds | 6.8 | 21.8 | 8.4 | 0.358 | 29.6% | 6.6 | 5.8 | 0.560 |
| Previous + higher eye | 0.0 | 0.0 | 11.6 | 0.426 | 37.2% | 8.0 | 3.6 | 0.692 |
| Previous + joint MAP | 0.0 | 0.0 | 11.0 | 0.332 | 28.4% | 6.4 | 4.6 | 0.540 |
| Mass 0.5 + higher eye | 0.0 | 0.0 | 12.6 | 0.450 | 37.8% | 9.4 | 3.2 | 0.754 |
| Mass 0.5 + joint MAP | 0.0 | 0.0 | 13.0 | 0.358 | 30.2% | 8.4 | 4.6 | 0.638 |

The mass penalty sums products of probabilities over the 25 possible consistent triples and minimizes the negative logarithm of that sum. The CDF product loss matches the patient cumulative probabilities to products of the two eye CDFs, an approximation using conditional independence. The bounds loss penalizes only values outside the feasible range given those eye CDFs. All five training settings preserved the original ordinal supervision.

The last four rows impose a rule after referral. Taking the higher eye grade leaves the eye predictions intact. Joint maximum a posteriori (MAP) decoding chooses the consistent triple with the highest product of the three probabilities, so it can change eye grades too. Both rules force zero disagreement. With the previous weights, MAP gave the lowest observed patient MAE, 0.332, but increased misses from 6.0 to 6.4 and cost from 0.530 to 0.540. The earlier [Atto and DINOv3 late-fusion baselines](multiview.md#results-on-200-eyes-and-100-patients) gave MAE 0.450 and 0.414 without referral. They use a different workload.

## Where did the conflicts go?

A post hoc analysis paired each patient's decisions within each seed. Among the original seven conflicts on average, 2.8 became correct agreements and 1.0 became incorrect agreements. Another 3.2 remained conflicts. There were 2.8 new conflicts, bringing the total to 6.0. A further 1.4 patients changed from both correct to both wrong, compared with 0.2 in the opposite direction. These categories assess only the grade 3 boundary.

The original model with MAP decoding resolved 4.2 of the seven conflicts correctly and 2.8 incorrectly. This explains why a deterministic consistency rule can remove every conflict while retaining substantial error. The transition matrices are aggregate counts, with rows representing original decisions and columns representing the comparison.

## Design and limits

The two frozen encoders, training normalization, four views per patient, learning schedule and five seeds match the earlier study. We retrained and verified the weights of all ten original joint heads before fitting 50 new heads. All 101 historical evaluation rows replayed exactly. The study used 200 training patients and the same 100 DeepDRiD validation patients as the preceding work. For each of 2,000 paired bootstrap draws, we resampled patients with their views, recomputed the referral order and averaged across seeds. Intervals condition on these fitted models. In the comparison JSON, paired differences for count outcomes are fractions of the entire cohort. Multiply by 100 to recover changes in counts for this cohort.

This is exploratory work on a reused cohort. Secondary contrasts are unadjusted. The five seeds are training repetitions. The fallback is another model and no human review outcomes are available. The reserved APTOS test images remain untouched.

## Reproduce

Complete the [multi-view setup](multiview.md#limits-and-reproduction). Keep the original caches and models available locally. Only aggregate results are tracked. The plot can be regenerated from the comparison JSON.

```bash
python -m modules.diabetic_retinopathy.training.train_hierarchy
python -m modules.diabetic_retinopathy.evaluation.compare_hierarchy
python -m modules.diabetic_retinopathy.evaluation.hierarchy_transitions
python -m modules.diabetic_retinopathy.evaluation.plot_hierarchy
python -m pytest -q
```
