# Can held-out teacher uncertainty improve referral?

**The primary result was inconclusive.** On Messidor-2 the original auxiliary student averaged 61.4 grade errors among 172 accepted images. Replacing only its uncertainty target with out-of-fold (OOF) predictions gave 60.8. The change was **−0.35 percentage points** with a paired 95% bootstrap interval of **−1.63 to +1.74**. Three seeds improved, one tied and one deteriorated. Compared with ordinary soft distillation the change was −0.12 points (−2.44 to +2.67).

[Prespecified protocol](oof-protocol.md) · [Fold audit](../reports/oof/folds.json) · [Per-seed results](../reports/oof/runs.csv) · [Means and intervals](../reports/oof/comparison.json) · [Earlier benchmark](ood-distillation.md)

![Five-seed differences in accepted error with paired intervals crossing zero on both external cohorts](../reports/oof/comparison.png)

## What changed in training?

We trained 25 GroupDRO linear heads on frozen DINOv3 CLS features. Each of five folds was predicted by five heads trained on the other four folds. Every source row received exactly one held-out ensemble prediction. The full-data ensemble remained the evaluation reference. The 2,229 APTOS Grouped v2 primary images and 405 cleaned IDRiD training images produced 2,539 groups. In IDRiD, 188 perceptual hash candidate pairs formed 310 components including singletons. The largest had 46 images. Grouping is conservative and patient identity remains unknown.

On those 2,634 rows the teacher's grading error rose from 23.31% in sample to 27.71% out of fold. Mean uncertainty (one minus the maximum of the mean probabilities) rose from 0.3553 to 0.3690. The held-out heads also trained on fewer examples, so this comparison cannot isolate the effect of memorization.

We added four student objectives with five matched seeds each. All use frozen ConvNeXt V2 Atto features and the same [student losses](../modules/diabetic_retinopathy/training/distill.py). **OOF uncertainty only** keeps full-data soft and ordinal targets. **OOF grades only** changes those targets and keeps full-data uncertainty. **Both OOF** changes both. **OOF soft KD** uses held-out soft targets alongside hard grades without auxiliary, ordinal or feature losses. True training labels and the student feature normalization stay fixed. Only the supervised teacher heads were cross-fitted.

## Same workload, different kinds of error

M denotes 216 screened Messidor-2 images and D denotes 215 screened DDR images. Each method accepts the 172 lowest scores in each cohort. F1 is macro F1 over the full cohort. AURC averages grading error over all acceptance levels. Error is the fraction of wrong grades among accepted images. Misses count accepted images graded below 3 among the 13 true grade 3–4 cases in M and 92 in D. Lower values are preferable except for F1. Student entries average five seeds. The teacher is one ensemble.

| Model or score | M F1 | M AURC | M error | M misses | D F1 | D AURC | D error | D misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 0.4553 | 0.2543 | 31.98% | 0.0 | 0.3037 | 0.5422 | 59.88% | 29.0 |
| Hard labels | 0.2808 | 0.3225 | 37.79% | 2.6 | 0.2639 | 0.6559 | 66.74% | 35.0 |
| Soft KD | 0.3261 | 0.2561 | 35.47% | 1.2 | 0.2996 | 0.6052 | 64.07% | 31.6 |
| Ordinal + features | 0.3324 | 0.2629 | 35.70% | 1.6 | 0.3062 | 0.5921 | 63.49% | 29.2 |
| Original auxiliary | 0.3061 | 0.2922 | 35.70% | 2.0 | 0.3000 | 0.5857 | 64.88% | 33.6 |
| OOF uncertainty only | 0.3108 | 0.2869 | 35.35% | 2.6 | 0.2992 | 0.5620 | 64.30% | 36.4 |
| OOF grades only | 0.3335 | 0.2872 | 35.23% | 1.4 | 0.3053 | 0.5793 | 64.30% | 33.0 |
| Both OOF | 0.3213 | 0.2911 | 36.63% | 2.2 | 0.2979 | 0.5584 | 63.95% | 34.8 |
| OOF soft KD | 0.3203 | 0.2545 | 34.53% | 1.4 | 0.2943 | 0.5947 | 63.60% | 32.4 |
| Original, confidence | 0.3061 | 0.2632 | 34.53% | 1.4 | 0.3000 | 0.5983 | 63.84% | 31.0 |
| OOF uncertainty, confidence | 0.3108 | 0.2614 | 33.84% | 1.0 | 0.2992 | 0.6072 | 63.84% | 31.6 |
| OOF grades, confidence | 0.3335 | 0.2542 | 33.49% | 1.2 | 0.3053 | 0.5879 | 64.42% | 32.2 |
| Both OOF, confidence | 0.3213 | 0.2567 | 34.19% | 1.6 | 0.2979 | 0.5918 | 63.60% | 32.2 |

- **Ranking and the operating point diverged.** On DDR, changing only the uncertainty target improved AURC from 0.5857 to 0.5620. At 172 accepted images, errors fell by one per seed on average, while severe undercalls rose from 33.6 to 36.4. The accepted error change was −0.58 points (−2.21 to +1.28). Agreement with the teacher stayed at 75.8%. On the 280-image APTOS evaluation half, error at 224 accepted images changed from 15.89% to 16.07%.
- **The review score mattered.** The last four rows use one minus maximum grade probability on the same four auxiliary models. On Messidor-2, using this score for the OOF grades model reduced accepted error from 35.23% to 33.49% with identical predictions. On DDR it moved from 64.30% to 64.42%. These secondary comparisons are exploratory.
- **A source cutoff changes workload.** With separate thresholds set for 80% retention on 280 APTOS calibration images, the original and OOF uncertainty students accepted 79.8% and 72.2% of Messidor-2. Their respective errors were 35.9% and 33.8%. Equalizing capacity substantially narrowed the difference. Fixed-capacity ranking needs the whole batch and is retrospective.

## Interpretation and reproducibility

Keep ordinary soft KD as a reference. For a follow-up, test whether predicting the student's own out-of-fold errors and explicitly counting severe undercalls improves referral at fixed capacity. These results do not justify deployment. The cohorts have been reused. Paired image bootstrap intervals rerank each sample using the same draws across seeds and methods. They condition on the trained models, cannot account for unknown patient clustering and are unadjusted for secondary comparisons. The 697 reserved APTOS test images remain untouched.

Complete the [previous setup and student runs](ood-distillation.md#reproduce) first. The fold audit records the scikit-learn version and ordered fold fingerprint. Use scikit-learn 1.9.1 to reproduce this split. Local caches hold all per-image predictions and model weights. The evaluation checks the previous teacher, 75 student grading rows and 78 fixed-capacity rows before saving. The plot uses the aggregate JSON alone.

```bash
python -m modules.diabetic_retinopathy.training.oof
python -m modules.diabetic_retinopathy.training.distill_oof
python -m modules.diabetic_retinopathy.evaluation.compare_oof
python -m modules.diabetic_retinopathy.evaluation.plot_oof
python -m pytest -q
```

See the [data sources and screening](multisource.md#data-and-controls) for cohort selection and limitations. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
