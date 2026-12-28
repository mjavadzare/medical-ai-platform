# Online test-time adaptation

**The same update helped on one cohort and hurt the point estimate on the other.** The [primary comparison](test-time-adaptation-protocol.md) used mean alignment on DINOv3 source GroupDRO. On Messidor-2, macro F1 changed by −0.0202 and the interval included zero. On balanced DDR, it increased by 0.0457. Both cohorts informed this follow-up through the [previous benchmark](multisource.md). These results are exploratory and the deployed model remains unchanged.

[107 configurations in CSV](../reports/test_time_adaptation/summary.csv) · [Seed and order results](../reports/test_time_adaptation/comparison.json) · [Protocol](test-time-adaptation-protocol.md)

![Macro F1 by model and adaptation method, with DDR order effects](../reports/test_time_adaptation/comparison.png)

## Main comparison

Each entry compares mean alignment with its own frozen classifier. The interval comes from 1,000 paired bootstrap draws that preserve grade counts, shuffle the sampled images and replay adaptation from zero each time. All five training seeds share each draw. The point estimate averages five fixed orders and five seeds. The intervals reflect image sampling and order variation, conditional on the fitted models and case mix.

| Target | Static F1 | Mean F1 | Change [95% interval] | Range over five orders | File order F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Messidor-2 · 350 | 0.4390 | 0.4189 | −0.0202 [−0.0667, +0.0577] | 0.4084–0.4277 | 0.4064 |
| DDR · 250 | 0.3015 | 0.3472 | +0.0457 [+0.0110, +0.0749] | 0.3298–0.3529 | 0.4325 |

**Order matters.** The DDR sample is stored in blocks of 50 images per grade. Running mean alignment in that order would raise the apparent score from 0.3472 to 0.4325. Changes to the model state depend on which images arrived earlier. Neither file order nor a random permutation represents verified clinical chronology.

**Duplicate sensitivity analysis.** We removed all previously flagged perceptual matches before restarting each stream. Among 216 remaining Messidor-2 images, macro F1 changed from 0.4583 to 0.4408. Among 215 DDR images, it changed from 0.3029 to 0.3353. The directions persisted. These filtered samples have different grade distributions.

## Five-grade macro F1

### Messidor-2

| Frozen model | Static | Mean | Diagonal | Entropy | InfoMax |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · width GroupDRO | 0.1976 | 0.2669 | 0.2734 | 0.2008 | 0.1947 |
| ResNet50 · pooled | 0.1943 | 0.2864 | 0.3041 | 0.1956 | 0.1922 |
| ResNet50 · source GroupDRO | 0.2135 | 0.3456 | 0.3586 | 0.2084 | 0.2194 |
| DINOv3 · views + width GroupDRO | 0.2888 | 0.3011 | 0.2941 | 0.2770 | 0.2891 |
| DINOv3 · pooled | 0.3924 | 0.3536 | 0.3666 | 0.3760 | 0.3902 |
| DINOv3 · source GroupDRO | 0.4390 | 0.4189 | 0.4092 | 0.4235 | 0.4413 |

### Balanced DDR

| Frozen model | Static | Mean | Diagonal | Entropy | InfoMax |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 · width GroupDRO | 0.1985 | 0.2492 | 0.2537 | 0.1975 | 0.2001 |
| ResNet50 · pooled | 0.2339 | 0.2395 | 0.2492 | 0.2190 | 0.2334 |
| ResNet50 · source GroupDRO | 0.2365 | 0.2874 | 0.2906 | 0.2281 | 0.2386 |
| DINOv3 · views + width GroupDRO | 0.3678 | 0.3756 | 0.3769 | 0.3377 | 0.3709 |
| DINOv3 · pooled | 0.3003 | 0.3223 | 0.3235 | 0.2837 | 0.3012 |
| DINOv3 · source GroupDRO | 0.3015 | 0.3472 | 0.3410 | 0.2912 | 0.3069 |

## What the scores hide

- **ResNet50 source GroupDRO.** Diagonal alignment improved macro F1 on both targets. On Messidor-2, the fraction assigned to the most common predicted grade fell from 94.80% to 59.94%, yet mean absolute grade error increased from 0.7326 to 0.7965.
- **DINOv3 source GroupDRO.** InfoMax gave the highest observed Messidor-2 macro F1, just 0.0022 above static. Entropy minimization increased the dominant prediction share from 69.26% to 82.56% and raised the top-label calibration error from 0.0576 to 0.0979.
- **DINOv3 with the views projection and width GroupDRO.** On DDR, diagonal alignment improved macro F1 from 0.3678 to 0.3769. Sensitivity for grades 3–4 fell by 7.96 percentage points at the frozen cutoff. Specificity rose by 0.80 points. Picking a method by macro F1 alone would miss that tradeoff.

### Grade ≥3 decisions and grade errors

Cutoffs were fixed on APTOS validation before the original transfer benchmark. Achieved specificities differ. MAE is mean absolute grade error. ECE is ten-bin top-label expected calibration error.

| Target | Model | Adaptation | Sensitivity (%) | Specificity (%) | MAE | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Messidor-2 | ResNet50 · source GroupDRO | Static | 14.55 | 99.27 | 0.7326 | 0.2639 |
| Messidor-2 | ResNet50 · source GroupDRO | Diagonal | 53.64 | 97.96 | 0.7965 | 0.1216 |
| Messidor-2 | DINOv3 · views + width GroupDRO | Static | 59.09 | 97.26 | 0.7217 | 0.0719 |
| Messidor-2 | DINOv3 · views + width GroupDRO | Diagonal | 63.27 | 96.05 | 0.8607 | 0.0915 |
| Messidor-2 | DINOv3 · source GroupDRO | Static | 54.55 | 100.00 | 0.5451 | 0.0576 |
| Messidor-2 | DINOv3 · source GroupDRO | Mean | 57.27 | 99.54 | 0.6699 | 0.0456 |
| Messidor-2 | DINOv3 · source GroupDRO | Diagonal | 68.91 | 98.67 | 0.6888 | 0.0596 |
| Messidor-2 | DINOv3 · source GroupDRO | Entropy | 54.55 | 100.00 | 0.5102 | 0.0979 |
| Messidor-2 | DINOv3 · source GroupDRO | InfoMax | 56.36 | 99.90 | 0.5387 | 0.0614 |
| DDR | ResNet50 · source GroupDRO | Static | 33.40 | 98.00 | 1.3640 | 0.5277 |
| DDR | ResNet50 · source GroupDRO | Diagonal | 33.12 | 96.80 | 1.2152 | 0.4229 |
| DDR | DINOv3 · views + width GroupDRO | Static | 53.40 | 95.07 | 0.9920 | 0.2472 |
| DDR | DINOv3 · views + width GroupDRO | Diagonal | 45.44 | 95.87 | 0.9312 | 0.2115 |
| DDR | DINOv3 · source GroupDRO | Static | 39.80 | 96.00 | 1.1056 | 0.3428 |
| DDR | DINOv3 · source GroupDRO | Mean | 39.88 | 96.00 | 0.9954 | 0.2631 |
| DDR | DINOv3 · source GroupDRO | Diagonal | 39.00 | 95.97 | 1.0139 | 0.2629 |
| DDR | DINOv3 · source GroupDRO | Entropy | 39.52 | 95.89 | 1.1602 | 0.3856 |
| DDR | DINOv3 · source GroupDRO | InfoMax | 39.88 | 96.00 | 1.0942 | 0.3343 |

## Design and limits

Each stream starts with a frozen head. The first 16 predictions use the original model. Each subsequent batch uses only earlier, unlabeled inputs for adaptation. The final partial batch contributes to scoring. Nothing carries across targets, heads, orders or methods. No target labels, prevalence estimates or future batches enter the updates.

- **Mean** offsets the difference between past target and training means. The correction grows as n/(n + 64). For these linear heads it can be computed directly from logits.
- **Diagonal** also adjusts feature spread using a clipped ratio of source and past target standard deviations.
- **Entropy** takes one bounded gradient step on a five-value logit bias after each batch. **InfoMax** adds a batch diversity term. These methods leave encoder and classifier parameters frozen.

Before adaptation we replayed 30 checkpoints and verified all 60 model–cohort combinations against the previous metrics and confusion matrices. The CSV includes 83 original static models and 24 adapted configurations. For each adapted configuration the main metrics average 25 runs on the same images. Order ranges use the five seed-averaged scores. The JSON includes individual scores and averaged confusion matrices. The CSV uses fractional sensitivities and specificities, AUROC for grade ≥2, and an explicit 3 suffix for grade ≥3.

Messidor-2 uses third-party labels and includes just 22 grade 3–4 images. We acknowledge the LaTIM laboratory and Messidor program partners for providing the images. DDR is a balanced stress test. See the [data sources and audits](multisource.md#data-and-controls). The intervals do not account for patient clustering, model refitting, prior target exposure or multiple comparisons. Other contrasts and ranks are descriptive. All 697 reserved APTOS test images remain untouched.

## Reproduce

Complete the [multi-source study](multisource.md#reproduce) first, keeping its local checkpoints and caches. Run these commands from the repository root.

```bash
python -m modules.diabetic_retinopathy.evaluation.tta_controls
python -m modules.diabetic_retinopathy.evaluation.compare_tta
python -m modules.diabetic_retinopathy.evaluation.plot_tta
python -m pytest -q
```

The comparison repeats the controls before any adaptation. The chart and report tests use committed aggregates alone.
