# Risk-controlled adaptation protocol

Freeze before computing new results. This retrospective follow-up reuses the [patient-budget experiment](label-efficient.md), including the two frozen encoders, 200 DeepDRiD training patients, main and strict screens, five patient folds and ten nested random permutations per fold. The objective is a selective grade-zero call. Every other patient remains unresolved by this binary rule. There is no change to the five-grade referral system.

## Budget and fitting

Count all target patients used for fitting and calibration. Take the first floor(B/2) patients for fitting and the remainder for calibration at B = 10, 25, 50, 100, 200. At 200 also examine 50/150 and 150/50 fit/calibration splits. Use the previous permutation prefixes, without class-based redraws. Skip infeasible budgets. Never use calibration patients in head training or feature normalization. Never use held-out labels to make decisions.

Reuse the two previous source-anchored and joint heads with the smaller training prefix. For a risk-constrained variant, project each anchored head, including its intercept in source-standardized coordinates, to the nearest coefficients giving every grade 3–4 fitting patient a logit at most −1. Average the two field logits. Use the source as the initial head on single-class prefixes. No severe fitting examples means no projection. This margin constrains training examples only.

## Decision rules

- The false-zero target is 10% among grades 1–4. For n such calibration patients, use the floor((n+1)/10)-th largest score as threshold and require a strictly greater score. A rank of zero disables calls. Include source with all B labels for calibration, source with only the calibration suffix, anchored, joint and projected heads. Also record projected scores at the fixed zero threshold (inclusive) and compare with full-budget historical results.
- Selective agreement requires both projected and source scores to clear their respective suffix thresholds.
- Severity-aware conformal adds a second condition to the projected rule using the same rank construction with divisor 20 among grades 3–4 (5% target). Report how often the cutoff is finite. Never relax the target for sparse calibration samples.
- For a high-confidence alternative, use the largest positive rank k such that P[Binomial(n, 0.10) < k] ≤ 0.05 on the projected head, or disable calls. The confidence statement requires independent, identically distributed calibration and future nonzero scores from a fixed model. Split conformal targets marginal error under exchangeability within the relevant group. No guarantee applies to an individual fold's observed rate, arbitrary shift, or clinical safety. These are research targets.

## Analysis

Primary comparison on each main site is DINOv3 at B = 200, projected with 100/100 split versus source calibrated on all 200. Report paired differences in grade-zero recall, false zero among grades 1–4 and severe-to-zero among grades 3–4. Average decisions over ten repeats per patient, pool patients across held-out folds, and resample within fold and grade 2,000 times with paired indices. Give percentile 95% intervals conditional on the observed fits and calibration sets. No multiplicity correction. Report repeat variation separately. A single severe patient yields no useful bootstrap uncertainty.

For every rule report held-out rates, zero-call fraction, finite threshold frequency, and repeats exceeding the nominal nonzero target. Also compare ranking by fold-average AUROC and interpolated recall at exactly 10% false zeros on the held-out ROC as an oracle diagnostic, never a threshold for inference. Replay prior anchored and joint fold counts for matching prefix sizes and compare with previous full-budget fixed decisions. Remaining analyses are exploratory. ODIR grades use keyword proxies. All cohorts have informed research and the reserved APTOS test set remains untouched.
