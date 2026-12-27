# Shortcut mitigation on Grouped v2

**Mixed augmentation with consistency regularization reduced average probability drift from 7.49 to 4.47 percentage points (40.3% relative reduction).** It was the most stable method under the two prespecified changes. The outline-only control still carried label information.

We trained 30 five-grade linear classifiers from scratch on 2,229 primary training images and compared them on the same 560 validation images. All heads used a frozen ImageNet ResNet50, with no historical DR weights. The 697 test images remain reserved. This study measures how a new head uses fixed features. It cannot establish how end-to-end fine-tuning would behave.

The [protocol](mitigation-protocol.md) was committed before fitting. The [original audit](shortcut-audit.md) used a different model and evaluation population. Its numbers are not a baseline for these runs.

![Changes in validation performance and sensitivity relative to baseline](../reports/shortcut_mitigation/comparison.png)

## Unmodified validation images

Means across five independently fitted heads per method. The spread alongside macro F1 is the sample standard deviation across seeds. AUROC ranks grades 2–4 against 0–1. ECE measures top-label calibration with 10 equal-width bins. Brier scores sum squared probability errors across all five classes. Lower values are preferable for both calibration error and Brier score.

| Training method | Macro F1 ± SD | QWK | AUROC | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../reports/shortcut_mitigation/baseline.json) | 0.5982 ± 0.0088 | 0.8470 | 0.9727 | 0.0262 | 0.2951 |
| [Width weights](../reports/shortcut_mitigation/width.json) | 0.6127 ± 0.0045 | 0.8544 | 0.9723 | 0.0348 | 0.2943 |
| [Background](../reports/shortcut_mitigation/background.json) | 0.6149 ± 0.0053 | 0.8527 | 0.9714 | 0.0384 | 0.2976 |
| [Scale](../reports/shortcut_mitigation/scale.json) | 0.6011 ± 0.0049 | 0.8493 | 0.9721 | 0.0236 | 0.2953 |
| [Mixed](../reports/shortcut_mitigation/mixed.json) | 0.6117 ± 0.0049 | 0.8527 | 0.9718 | 0.0339 | 0.2941 |
| [Mixed + consistency](../reports/shortcut_mitigation/consistent.json) | 0.5993 ± 0.0059 | 0.8441 | 0.9713 | 0.0320 | 0.2944 |

Background augmentation had the highest mean macro F1, with higher calibration error than baseline. The strong binary AUROCs obscure difficult individual grades. Across arms, mean recall was only 27–33% for grade 3 (27 validation images) and 35–40% for grade 4 (42 images). Every linked run includes its confusion matrix with true grades in rows and predictions in columns.

## Paired sensitivity

Drift is the mean absolute change in the summed probability of grades 2–4, in percentage points (pp). Exterior gray 32 and 96 affect only the 530 eligible images. The 30 unchanged controls passed for all 30 models. The scale intervention resizes the full image to 196 px on a 224 px black canvas for all 560 images. Gray 96 lies outside the training fill range. Scale 196 lies inside the range used for augmentation and can change resolution as well as geometry.

| Method | Gray 32 | Gray 96 | Scale | Primary mean | Outline AUROC | Shortlisted |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | 6.43 | 6.92 | 8.05 | 7.49 | 0.6507 | Reference |
| Width weights | 6.54 | 7.07 | 7.25 | 7.16 | 0.6492 | No |
| Background | 3.66 | 3.99 | 8.02 | 6.01 | 0.6615 | Yes |
| Scale | 8.47 | 9.39 | 5.91 | 7.65 | 0.7391 | No |
| Mixed | 3.56 | 4.25 | 6.21 | 5.23 | 0.6697 | Yes |
| Mixed + consistency | 3.01 | 3.27 | 5.66 | 4.47 | 0.6862 | Yes |

The primary mean gives equal weight to gray 96 and scale. Three methods passed both sensitivity and clean-performance criteria on point estimates. Background alone barely lowered scale drift. Scale alone increased gray 96 drift. Mixed + consistency had the lowest primary mean. Relative to baseline, the mean number of grade changes per seed fell from 63.8 to 37.6 under gray 96 and from 135.2 to 56.0 under scaling. The corresponding changes in the grade ≥2 flag fell from 32.2 to 18.6 and from 50.8 to 30.6. Flips measure stability, regardless of correctness.

### Uncertainty and residual risk

| Mixed + consistency minus baseline | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Gray 96 drift | −3.65 pp | −4.37 to −2.95 pp |
| Scale drift | −2.39 pp | −3.03 to −1.80 pp |
| Primary mean drift | −3.02 pp | −3.50 to −2.57 pp |
| Clean macro F1 | +0.0011 | −0.0230 to +0.0235 |
| Clean AUROC | −0.0014 | −0.0033 to +0.0006 |

The 1,000 paired bootstrap draws preserve grade counts and reuse image indices across methods and seeds. Intervals condition on these fitted heads and omit patient clustering, refitting and selection effects. The macro F1 interval includes losses larger than the 0.01 screening tolerance. The results do not establish equivalent clean performance.

The selected method's outline-only AUROC rose from 0.651 to 0.686 on artificial inputs without retinal texture. It also had higher ECE than baseline. Smaller drift under these specific interventions does not establish independence from framing. For follow-up, compare with the mixed arm without consistency on independent acquisition sources and check calibration and grade-wise recall before considering deployment.

## Width strata

Mean binary AUROC by original field width, measured at red threshold 25. Counts in parentheses give the number of grade ≥2 images out of the total.

| Method | <170 px (3/73) | 170–189 px (76/87) | ≥190 px (138/400) |
| --- | ---: | ---: | ---: |
| Baseline | 1.0000 | 0.9426 | 0.9621 |
| Width weights | 1.0000 | 0.9359 | 0.9615 |
| Background | 1.0000 | 0.9328 | 0.9602 |
| Scale | 1.0000 | 0.9074 | 0.9629 |
| Mixed | 1.0000 | 0.9175 | 0.9617 |
| Mixed + consistency | 1.0000 | 0.9031 | 0.9624 |

Every intervention ranked cases less well in the middle bin, which has only eleven negatives. The narrowest bin has only three positives. Neither is sufficient for a strong subgroup claim. Width does not identify a device or patient.

## Reproduce

From the repository root, use the training environment, original local PNGs and reviewed manifest. Torchvision needs the exact ImageNet weights in its cache or network access on first use. The feature extractor checks their SHA-256 digest. It recomputes all views by default.

```bash
python -m modules.diabetic_retinopathy.training.frame_features
python -m modules.diabetic_retinopathy.training.mitigation
python -m modules.diabetic_retinopathy.evaluation.compare_mitigation
python -m modules.diabetic_retinopathy.evaluation.plot_mitigation
python -m modules.diabetic_retinopathy.evaluation.export_mitigation baseline --seed 10
python -m modules.diabetic_retinopathy.evaluation.export_mitigation consistent --seed 10
python -m pytest -q
```

For a baseline-only run use `frame_features --stage original` and `mitigation --arms baseline` with the same module prefixes. The chart can be rebuilt from [comparison.json](../reports/shortcut_mitigation/comparison.json) alone. The comparison replays every checkpoint against its stored clean metrics before scoring interventions.

Local embeddings, head weights and exported checkpoints stay under `data/processed/diabetic_retinopathy/mitigation/` outside Git. The optional export command accepts any arm and seed in the protocol. It rebuilds a full PyTorch checkpoint and verifies its raw outputs through `DRPredictor` on 16 validation images. Seed 10 serves as a reproducible example. Selection uses the five-run means. These checkpoints have no fitted temperature and do not replace the serving model.
