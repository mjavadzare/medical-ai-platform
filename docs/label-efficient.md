# How many local labels help grade-zero recognition?

DINOv3 benefited from keeping the DeepDRiD head as a starting point. At 50 target labels per fit, anchored adaptation improved ranking on the main Tianjin and ODIR samples. The EyePACS gain was small and the direction reversed on strict Tianjin. A fixed score threshold produced frequent false zeros. **Keep the existing five-grade referral system as the research reference.**

[Protocol fixed before fitting](label-efficient-protocol.md) · [Aggregate metrics](../reports/label_efficient/comparison.json) · [Fold and repeat counts](../reports/label_efficient/folds.csv) · [Previous probe study](representation.md)

![Target patient learning curves for both encoders and all three main sites](../reports/label_efficient/curves.png)

## Primary comparison

AUROC ranks patients with worse-eye grade zero above patients with grades 1–4. The same patient folds reproduce all 120 earlier source and full-local fold AUROCs across the main and strict screens. SD describes variation in the anchored five-fold mean across ten draws of the labeled training subset.

| Site | Patients | Zero-shot DINOv3 | Anchored at 50 | SD | Paired difference (95% interval) | Full local |
|---|---:|---:|---:|---:|---:|---:|
| EyePACS | 2,288 | 0.673 | 0.680 | 0.009 | +0.008 (−0.007 to +0.023) | 0.764 |
| Tianjin | 500 | 0.554 | 0.619 | 0.023 | +0.064 (+0.027 to +0.106) | 0.681 |
| ODIR | 1,485 | 0.616 | 0.687 | 0.016 | +0.071 (+0.052 to +0.089) | 0.770 |

Differences use unrounded values. Intervals use 2,000 paired resamples within held-out grade and fold, sharing patient draws across repeats. They condition on fitted scores, exclude refitting uncertainty and have no correction for three contrasts. All sites have informed prior research. ODIR uses [keyword-derived proxy grades](dro-defer.md#new-external-data).

## Label efficiency

Every column below uses the same target patients within each site, fold and repeat. Anchored regularizes changes to the source classifier. Joint pools source and target training patients. Linear and prototype learn from the target prefix alone when both classes are present. CORAL uses only unlabeled target features. The source uses 200 DeepDRiD patients. Full local uses 1,830–1,831 EyePACS, 400 Tianjin or 1,188 ODIR patients per fit.

| DINOv3 | Patients | Anchored | Joint | Linear | Prototype | CORAL |
|---|---:|---:|---:|---:|---:|---:|
| EyePACS | 10 | .681 | .687 | .543 | .541 | .673 |
| | 25 | .675 | .688 | .564 | .554 | .679 |
| | 50 | .680 | .694 | .598 | .569 | .687 |
| | 100 | .689 | .699 | .638 | .595 | .692 |
| | 200 | .707 | .712 | .679 | .625 | .696 |
| Tianjin | 10 | .578 | .575 | .542 | .538 | .557 |
| | 25 | .591 | .588 | .560 | .558 | .560 |
| | 50 | .619 | .609 | .596 | .593 | .574 |
| | 100 | .637 | .633 | .619 | .609 | .577 |
| | 200 | .657 | .656 | .651 | .635 | .579 |
| ODIR | 10 | .634 | .639 | .586 | .589 | .609 |
| | 25 | .662 | .662 | .624 | .627 | .611 |
| | 50 | .687 | .684 | .662 | .659 | .613 |
| | 100 | .712 | .708 | .697 | .683 | .618 |
| | 200 | .731 | .729 | .725 | .702 | .621 |

- On EyePACS, joint training with 10 labels (.687) already exceeded target linear fitting with 200 (.679). CORAL with 200 unlabeled patients reached .696. At 200 labels joint training closed 43% of the observed gap between zero-shot and full local.
- On Tianjin, anchored fitting with 50 labels matched the rounded AUROC of linear fitting with 100 (.619). At 200 labels it closed 81% of the gap. On ODIR, anchored fitting with 200 closed 75%. Gap fractions use the gain over zero-shot divided by the full-local gain. The local reference depends on site size.
- At 200 labels, Atto joint reached .665 on EyePACS and .624 on Tianjin. Atto linear reached .709 on ODIR. DINOv3 led at this budget on every main sample. Small differences between methods are descriptive.
- At budget 10, 3/50 EyePACS fits and 1/50 Tianjin fits had one class, with none on ODIR. The corresponding strict counts were 2, 7 and 0. Anchored, linear and prototype retained the source predictions for those fits. All larger prefixes contained both classes.

## Sensitivity to the stricter overlap screen

| DINOv3 | Patients | Zero-shot | Anchored 50 | Joint 50 | Linear 50 | CORAL 50 | Full local |
|---|---:|---:|---:|---:|---:|---:|---:|
| EyePACS | 1,216 | .668 | .676 | .687 | .598 | .683 | .751 |
| Tianjin | 108 | .474 | .369 | .425 | .322 | .496 | .277 |
| ODIR | 1,086 | .627 | .694 | .691 | .664 | .629 | .773 |

Strict Tianjin contains only 21 nonzero patients and one severe case. Its anchored DINOv3 AUROC decreased from .445 to .433 to .369 with 10, 25 and 50 labels. Atto also declined from .620 zero-shot to .574 at 50. The training folds contain 86–87 patients, so 100 and 200 were omitted. The strict and main samples overlap. A change in sample composition can affect these estimates and the mechanism remains unresolved.

## Ranking and decision errors

At a fixed score of zero the three percentages in each cell are **grade-zero recall / false zero among grades 1–4 / false zero among grades 3–4**. Counts pool held-out patients, then rates average over repeats. The denominators are unique patients within a site. Severe cases are a subset of nonzero cases.

| DINOv3 | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Denominators | 1,615 / 673 / 121 | 364 / 136 / 7 | 881 / 604 / 82 |
| Zero-shot | 9.72 / 4.46 / 0.83 | 68.41 / 61.76 / 14.29 | 12.94 / 7.45 / 0.00 |
| Anchored 50 | 69.73 / 44.29 / 15.37 | 69.18 / 54.71 / 15.71 | 60.58 / 34.93 / 6.46 |
| Anchored 200 | 73.31 / 42.84 / 13.14 | 68.71 / 47.35 / 2.86 | 66.73 / 33.96 / 4.88 |
| Joint 200 | 90.74 / 64.71 / 30.33 | 93.93 / 78.75 / 15.71 | 82.17 / 50.18 / 10.73 |

The [earlier five-grade system](grade-zero.md) with joint risk KD and constrained referral had grade-zero ranking AUROCs of .646, .568 and .647 and severe-to-zero rates of 3.14%, 0% and 1.22% respectively. It used a different score, full-cohort ranking, a five-way decision and a 20% referral budget. The binary experiments use within-fold ranking with no referral. These comparisons give context only. Severe-to-zero covers a narrower event than any severe miss. Tianjin has too few severe patients for a stable estimate.

The next experiment should allocate a fixed total target budget between fitting and threshold calibration, compare at matched false-zero rates and measure severe errors in a separate evaluation fold. Preserve the original referral policy until new adjudicated bilateral data support a change.

## Reproduce

Follow the [previous study setup](representation.md#reproduce) through the numerical probes. The curves require the aligned feature caches. The figure and report audit use committed aggregates alone.

```bash
python -m modules.diabetic_retinopathy.evaluation.label_curves
python -m modules.diabetic_retinopathy.evaluation.plot_label_curves
python -m pytest -q tests/test_label_adaptation.py tests/test_label_curves.py tests/test_label_reports.py
```

The 14,000 aggregate rows cover five adaptive arms, two encoders, 28 feasible site-screen budgets, five folds and ten repeats. The zero-shot and full-local references appear separately in the JSON. No patient identifiers, embeddings or individual predictions are published. The reserved APTOS test set was unused.
