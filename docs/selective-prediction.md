# Uncertainty learning and selective prediction

**The learned error predictor did not improve the primary comparison.** On the static DINOv3 source GroupDRO ensemble, simple confidence ranked errors about as well on Messidor-2 and better on balanced DDR. The same APTOS retention target also produced very different review workloads across rules. These are simulated referrals. No images were sent to clinicians, no review outcomes were assumed and the serving API is unchanged.

[Protocol](selective-protocol.md) · [Source coefficients and thresholds](../reports/selective/locks.json) · [Comparison table](../reports/selective/summary.csv) · [Full results and curves](../reports/selective/comparison.json)

![Risk as more predictions are retained, with achieved retention at the frozen 80% setting](../reports/selective/comparison.png)

## How to read the comparison

Coverage is the fraction of predictions kept. Risk is the fraction of kept predictions whose five-grade argmax is wrong. The area under the risk–coverage curve (AURC) averages this risk from the most certain image through the full cohort. Lower is better. We average over permutations of tied scores. Random referral has expected risk equal to the error rate before referral.

We compare two different decisions. First, which rule ranks errors better at a **matched review budget**? This retrospective analysis uses the full set of scores for ranking. Second, how would a **fixed APTOS threshold** behave on another cohort? Only the latter uses a cutoff available before target evaluation. The two comparisons can give different results.

## Prespecified static DINOv3 source GroupDRO comparison

| Target | Confidence AURC | Learned AURC | Learned minus confidence [95% interval] |
| --- | ---: | ---: | ---: |
| Messidor-2 · 350 | 0.2570 | 0.2581 | +0.0011 [−0.0089, +0.0111] |
| Balanced DDR · 250 | 0.5369 | 0.6047 | +0.0678 [+0.0461, +0.0921] |

The intervals use 1,000 paired image bootstrap draws stratified by grade, conditional on the fitted models, APTOS split and target grade counts. Both targets had been studied previously. The intervals omit refitting, patient clustering and multiple comparisons. After removing the [perceptual match candidates](multisource.md#data-and-controls), confidence and learned AURC were 0.2543 and 0.2564 on Messidor-2, and 0.5422 and 0.6224 on DDR.

Learning also changed the calibration of the error estimates. The binary Brier score for predicting an incorrect grade rose from 0.2185 to 0.2658 on Messidor-2 and from 0.3279 to 0.4624 on DDR. Error AUROC measures how often an incorrect prediction is ranked as more uncertain than a correct one.

### At the same coverage

Without referral, the ensemble made 130 errors in 350 Messidor-2 images (37.1%) and 162 in 250 DDR images (64.8%). At 80% retention, every rule keeps exactly 280 and 200 images respectively.

| Target | Rule | AURC ↓ | Error AUROC ↑ | Risk at 50% | Risk at 70% | Risk at 80% | Risk at 90% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Messidor-2 | Confidence | 0.2570 | 0.6654 | 25.7% | 29.8% | 32.9% | 36.5% |
| Messidor-2 | Entropy | 0.2632 | 0.6602 | 25.7% | 29.4% | 33.2% | 36.2% |
| Messidor-2 | Margin | 0.2586 | 0.6625 | 25.7% | 30.6% | 33.2% | 34.6% |
| Messidor-2 | Disagreement | 0.2958 | 0.5934 | 30.3% | 34.3% | 33.9% | 35.9% |
| Messidor-2 | Learned | 0.2581 | 0.6568 | 24.0% | 31.4% | 33.6% | 37.1% |
| DDR | Confidence | 0.5369 | 0.6809 | 53.6% | 56.6% | 59.5% | 63.6% |
| DDR | Entropy | 0.5250 | 0.6959 | 51.2% | 56.6% | 59.0% | 63.1% |
| DDR | Margin | 0.5482 | 0.6653 | 54.4% | 57.1% | 61.0% | 63.1% |
| DDR | Disagreement | 0.5772 | 0.5834 | 59.2% | 62.3% | 63.5% | 65.8% |
| DDR | Learned | 0.6047 | 0.5686 | 62.4% | 61.1% | 64.0% | 63.6% |

### With the frozen APTOS 80% setting

A severe undercall here means an image graded 3 or 4 with an argmax prediction below 3. This differs from the binary probability cutoffs in earlier studies. Before referral the model made six such errors among 22 severe cases on Messidor-2 and 50 among 100 on DDR. The last column counts undercalls still retained and gives the number of retained severe images as its denominator.

| Target | Rule | Actual coverage | Referred | Errors among retained | Retained risk | Share of all errors referred | Retained severe undercalls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Messidor-2 | Confidence | 66.9% | 116 | 69/234 | 29.5% | 46.9% | 2/13 |
| Messidor-2 | Entropy | 64.6% | 124 | 64/226 | 28.3% | 50.8% | 2/14 |
| Messidor-2 | Margin | 74.3% | 90 | 83/260 | 31.9% | 36.2% | 4/15 |
| Messidor-2 | Disagreement | 77.7% | 78 | 93/272 | 34.2% | 28.5% | 5/17 |
| Messidor-2 | Learned | 91.7% | 29 | 119/321 | 37.1% | 8.5% | 5/13 |
| DDR | Confidence | 82.4% | 44 | 124/206 | 60.2% | 23.5% | 33/70 |
| DDR | Entropy | 78.4% | 54 | 115/196 | 58.7% | 29.0% | 23/61 |
| DDR | Margin | 84.8% | 38 | 131/212 | 61.8% | 19.1% | 38/78 |
| DDR | Disagreement | 63.2% | 92 | 97/158 | 61.4% | 40.1% | 19/42 |
| DDR | Learned | 86.4% | 34 | 138/216 | 63.9% | 14.8% | 42/72 |

On Messidor-2 the learned policy referred 29 images and captured 11 of the 130 errors. Confidence referred 116 and captured 61. The different workloads explain why a raw count of captured errors alone is insufficient. On DDR the learned rule retained 42 severe undercalls, including more than half of the 72 severe images it kept. None of these cutoffs establishes clinical safety.

## Comparison with test-time adaptation

We replayed all six base models from the [online study](test-time-adaptation.md) in five conditions. The 30 earlier individual-head macro F1 values were checked on both cohorts. The previous study averaged F1 across seeds. Here the ensemble first averages the five probabilities for each grade, then makes a single prediction. F1 below is measured before abstention. AURC is for the corresponding ensemble. An entropy update changes subsequent predictions, while an entropy score ranks the uncertainty of predictions already made.

| Target | DINOv3 source GroupDRO | Prior F1 | Ensemble F1 | Confidence AURC | Entropy AURC | Learned AURC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Messidor-2 | Static | 0.4390 | 0.4389 | 0.2570 | 0.2632 | 0.2581 |
| Messidor-2 | Mean alignment | 0.4189 | 0.4169 | 0.3639 | 0.3709 | 0.3186 |
| Messidor-2 | Diagonal alignment | 0.4092 | 0.4140 | 0.3715 | 0.3744 | 0.3235 |
| Messidor-2 | Entropy update | 0.4235 | 0.4284 | 0.2518 | 0.2539 | 0.2590 |
| Messidor-2 | InfoMax | 0.4413 | 0.4360 | 0.2578 | 0.2639 | 0.2599 |
| DDR | Static | 0.3015 | 0.3021 | 0.5369 | 0.5250 | 0.6047 |
| DDR | Mean alignment | 0.3472 | 0.3445 | 0.4974 | 0.4769 | 0.5823 |
| DDR | Diagonal alignment | 0.3410 | 0.3402 | 0.5084 | 0.4905 | 0.5882 |
| DDR | Entropy update | 0.2912 | 0.2930 | 0.5535 | 0.5406 | 0.5997 |
| DDR | InfoMax | 0.3069 | 0.3076 | 0.5342 | 0.5208 | 0.5985 |

Across all 30 combinations, learned AURC was lower than confidence AURC in 9 on Messidor-2 and 0 on DDR. The lowest observed AURC on Messidor-2 was 0.2518 for DINOv3 source GroupDRO with an entropy update and confidence ranking. DDR's lowest was 0.4511 for the DINOv3 views projection with width GroupDRO, mean alignment and entropy ranking. These are descriptive observations from correlated comparisons. AURC depends on the classifier's underlying error rate as well as the ordering.

## Design and reproduction

The [source split](../reports/selective/locks.json) uses 280 unique APTOS validation groups to learn a logistic error predictor and another 280 to determine cutoffs. The original classifiers remain frozen. Each of 30 predictors uses the mean probability vector, confidence, entropy, margin, disagreement among heads and expected distance from the predicted grade. Disagreement is the entropy of the mean distribution minus mean member entropy. All five seeds share an encoder. Their disagreement measures a limited component of uncertainty.

Adaptive models reset on each split and cohort and score each batch before updating. Ranking results average over five orders. At fixed cutoffs we pool counts for ratios and report counts per order in the CSV. Repeated orders do not increase the number of independent images. The CSV contains 1,200 operating points across two targets, six models, five adaptation settings, five rules and four nominal coverage levels. Rates are fractions. The JSON preserves pooled counts, including per-grade referrals. Empty rates are undefined.

Follow the [test-time adaptation reproduction steps](test-time-adaptation.md#reproduce) first. Then run these commands from the project root.

```bash
python -m modules.diabetic_retinopathy.evaluation.fit_selective
python -m modules.diabetic_retinopathy.evaluation.compare_selective
python -m modules.diabetic_retinopathy.evaluation.plot_selective
python -m pytest -q
```

The comparison verifies source coefficients and thresholds before scoring. No model or threshold is fit on target labels. All 697 reserved APTOS test images remain untouched. See [target provenance](multisource.md#data-and-controls) for third-party Messidor-2 grades and balanced DDR sampling. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
