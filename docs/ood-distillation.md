# Can a compact retinal model preserve the teacher's review behavior?

**The student was smaller and faster, but explicit uncertainty supervision gave mixed results.** It improved agreement with the teacher at the transferred threshold on DDR. With both students retaining exactly 172 images, the advantage disappeared. On the primary Messidor-2 comparison, the student trained on ordinary soft targets ranked grading errors better in all five seeds.

[Prespecified protocol](ood-distillation-protocol.md) · [Teacher detection scores](../reports/ood/teacher.json) · [All runs](../reports/distillation/comparison.json) · [Grading CSV](../reports/distillation/grading.csv) · [Equal-workload check](../reports/distillation/matched80.csv)

![Teacher and student detection AUROC, referral agreement and area under the risk–coverage curve](../reports/distillation/comparison.png)

## Detecting unsupported images and poor quality

We fit two feature-space detectors on 2,634 training images. One scores the distance to the tenth nearest normalized embedding. The other uses the minimum class Mahalanobis distance with a shared shrinkage covariance. The teacher has five linear heads on one DINOv3 CLS encoder. The student has one trained head on ConvNeXt V2 Atto. Both encoders are frozen, so the student feature distances are identical across training objectives. Any change in these distances reflects the choice of encoder. We evaluated model uncertainty separately.

| Positive group vs comparison | Teacher confidence AUROC | Teacher disagreement | Teacher Mahalanobis | Teacher 10-NN | Student 10-NN |
|---|---:|---:|---:|---:|---:|
| 128 chest radiographs vs APTOS | 0.471 | 0.996 | 1.000 | 1.000 | 1.000 |
| 280 blurred vs original APTOS | 0.442 | 0.964 | 0.999 | 0.997 | 1.000 |
| 60 ungradable vs 215 gradable DDR | 0.530 | 0.779 | 0.958 | 0.972 | 0.929 |
| 216 Messidor-2 vs APTOS | 0.602 | 0.637 | 0.767 | 0.704 | 0.904 |
| 215 gradable DDR vs APTOS | 0.463 | 0.654 | 0.852 | 0.819 | 0.872 |

Confidence here means one minus the largest predicted probability. The last two rows measure acquisition shift among supported retinal images. Rejecting those images indiscriminately would create unnecessary review. The single unsupported modality is a particularly easy test because resolution, color and anatomy all change together. Synthetic blur is a sensitivity check. Neither establishes general OOD detection capability.

### What happened at a fixed threshold?

We set the 10-NN cutoff on 280 APTOS calibration images at the higher empirical 95th percentile. We evaluated it on a separate 280-image APTOS subset. This is the earlier fit half and has been used in prior studies.

| Input | Teacher flags | Student flags |
|---|---:|---:|
| APTOS evaluation | 26/280 | 22/280 |
| Chest radiographs | 128/128 | 128/128 |
| Synthetic blur | 280/280 | 280/280 |
| Ungradable DDR | 60/60 | 58/60 |
| Gradable DDR | 83/215 | 86/215 |
| Messidor-2 | 23/216 | 110/216 |

The teacher's false positive rate at 95% detection of ungradable DDR was 11.2% on the retrospective ROC curve. At the actual APTOS cutoff it flagged **38.6%** of gradable DDR. Comparing ungradable DDR against APTOS instead would give 0.997 AUROC and obscure the within-DDR difficulty. The explicit student uncertainty score alone had 0.324 mean AUROC on this within-DDR check. The grading and OOD experiments use separate thresholds and do not simulate a combined clinical workflow.

## Transferring grading and uncertainty

We used the same 2,229 APTOS and 405 IDRiD training images for all 20 student runs. The student learns a 128-unit hidden layer and grade output. The four arms progressively introduce hard grades, the teacher's temperature-softened probabilities, cumulative grade probabilities plus feature alignment, and an auxiliary teacher uncertainty output. The teacher uncertainty target is one minus the largest probability after averaging five heads. It is a proxy for uncertainty. Supervision comes from in-sample teacher predictions. No OOD examples enter training.

The teacher row is one ensemble. Student numbers are means across five separately trained single models using matched seeds. We selected no seed. Review thresholds use only the APTOS calibration half and target 80% retention there. Agreement counts both shared referrals and shared acceptances. AURC measures error over increasing retention. Smaller AURC and uncertainty mean absolute error (MAE) are preferable. Agreement does not measure correctness.

| Messidor-2 | Macro F1 | QWK | AURC | Teacher MAE | Agreement | Retained | Accepted error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 0.4553 | 0.581 | 0.2543 | 0 | 100% | 65.7% | 29.6% |
| Hard grades | 0.2808 | 0.385 | 0.3225 | 0.345 | 61.5% | 77.2% | 37.4% |
| Soft targets | 0.3261 | 0.480 | 0.2561 | 0.143 | 69.2% | 70.1% | 33.4% |
| + ordinal and feature losses | 0.3324 | 0.489 | 0.2629 | 0.141 | 70.5% | 72.1% | 34.2% |
| + uncertainty, confidence score | 0.3061 | 0.481 | 0.2632 | 0.141 | 71.3% | 72.0% | 32.6% |
| + uncertainty, auxiliary score | 0.3061 | 0.481 | 0.2922 | 0.141 | 67.2% | 79.8% | 35.9% |

| DDR | Macro F1 | QWK | AURC | Teacher MAE | Agreement | Retained | Accepted error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 0.3037 | 0.542 | 0.5422 | 0 | 100% | 82.3% | 60.5% |
| Hard grades | 0.2639 | 0.426 | 0.6559 | 0.259 | 72.8% | 73.8% | 66.6% |
| Soft targets | 0.2996 | 0.498 | 0.6052 | 0.155 | 72.4% | 71.6% | 62.3% |
| + ordinal and feature losses | 0.3062 | 0.509 | 0.5921 | 0.149 | 75.3% | 73.4% | 62.7% |
| + uncertainty, confidence score | 0.3000 | 0.490 | 0.5983 | 0.151 | 72.8% | 70.8% | 62.1% |
| + uncertainty, auxiliary score | 0.3000 | 0.490 | 0.5857 | 0.143 | 78.7% | 84.1% | 64.8% |

The last two rows use identical weights and predicted grades. Changing only the review score increased AURC by 0.0290 on Messidor-2 and reduced it by 0.0126 on DDR. Compared with soft targets, the auxiliary score improved DDR agreement in all five seeds and AURC in four. At the transferred threshold, retained severe undercalls rose from 24.4 to 37.6 of 92 DDR cases per seed. These counts include true grades 3–4 accepted with predictions below 3. The two methods retained different numbers of images.

### Post hoc comparison at the same workload

After observing the retention difference we accepted the lowest-scoring floor(0.8 × cohort size) images for each method. This uses the evaluation score distribution and no labels for ordering. It requires the whole batch and is a retrospective diagnostic.

| External cohort | Policy | Accepted | Error | Agreement | Mean severe undercalls |
|---|---|---:|---:|---:|---:|
| Messidor-2 | Soft targets | 172/216 | 35.5% | 73.5% | 1.2/13 |
| Messidor-2 | Auxiliary | 172/216 | 35.7% | 73.3% | 2.0/13 |
| DDR | Soft targets | 172/215 | 64.1% | 76.6% | 31.6/92 |
| DDR | Auxiliary | 172/215 | 64.9% | 75.8% | 33.6/92 |

The observed DDR agreement improvement depended on the operating point. A useful follow-up is to train on held-out teacher predictions and explicitly rank student errors at a fixed review capacity. The current results do not justify replacing the deployed model.

## Cost and limits

The teacher has 21,596,569 parameters including all five heads. The auxiliary student has 3,429,262, a reduction of 84.1%. The training-only alignment projection is discarded. Median single-image CPU times were 287.2 ms and 70.5 ms in this local run, roughly 4.1× faster for the student. We timed 20 iterations after five warm-ups with one PyTorch thread, a preprocessed zero tensor, encoder and prediction heads. This excludes decoding, OOD bank lookup, storage and API overhead. No end-to-end latency or memory claim follows from this microbenchmark.

The cohorts have been used repeatedly in development. Patient linkage is unknown. Five seeds measure training variation and do not supply five independent populations. No claim of clinical performance follows. The 697 reserved APTOS test images remain untouched and the serving stack is unchanged.

## Reproduce

Complete the [multi-source setup](multisource.md#reproduce) and [conformal study](conformal-risk.md#reproduce), including the frozen encoder caches and the previous screened cohorts. Follow the original data terms. The first command retrieves [PneumoniaMNIST from MedMNIST v3](https://zenodo.org/records/10519652) by Yang et al. and the additional [DDR](https://github.com/nkicsl/DDR-dataset) test images through the same pinned mirror. The archive checksum and sampling rules are recorded in [the loader](../modules/diabetic_retinopathy/evaluation/ood_data.py). Radiographs are enlarged from 28 pixels. Grades of radiographs are unused. The additional DDR sample uses label 5 and the first 60 filenames ordered by hash. The image files, features and model checkpoints stay local.

```bash
python -m modules.diabetic_retinopathy.evaluation.ood_data --download
python -m modules.diabetic_retinopathy.evaluation.compare_ood
python -m modules.diabetic_retinopathy.training.distill
python -m modules.diabetic_retinopathy.evaluation.compare_distill
python -m modules.diabetic_retinopathy.evaluation.matched_referral
python -m modules.diabetic_retinopathy.evaluation.plot_distillation
python -m pytest -q
```

Only the aggregate comparison JSON is required to redraw the figure. See [data provenance](multisource.md#data-and-controls) for third-party grades, overlap screening and the balanced DDR sample. We acknowledge the LaTIM laboratory and Messidor program partners for providing Messidor-2 images.
