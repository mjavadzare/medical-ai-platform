# Diabetic retinopathy research roadmap

The current question is whether a smaller student can preserve a teacher's ordinal grading, uncertainty and referral behavior when the imaging population changes. The first independent evaluation of the frozen referral policies used 100 DeepDRiD patients.

The numbers below refer to the original twelve-week plan. They indicate the intended order of work. Several engineering and evaluation tasks began early.

| Plan | Evidence in this repository | Open work |
|---|---|---|
| 1 · Data integrity | The [Grouped v2 audit](dataset.md) checked exact copies, reviewed 139 candidate pairs and isolated conflicting groups. [Inference](../modules/diabetic_retinopathy/inference/preprocessing.py) reads preprocessing from the checkpoint. | Patient independence remains unknown. |
| 2 · Reproducible baseline | Frozen manifests, split fingerprints, [baseline replay](shortcut-mitigation.md) and automated tests are in place. | MLflow and Hydra integration from the original plan remains open. |
| 3 · Ordinal grading | [CORAL, CORN, cost-sensitive and other losses](ordinal-severity.md) were evaluated across matched seeds. | Carry grade-specific failure checks into student evaluation. |
| 4 · External transfer | [IDRiD](external-validation.md), [single-source](domain-generalization.md), [multi-source](multisource.md) and [online adaptation](test-time-adaptation.md) cover multiple settings. IDRiD training images later contributed to multi-source training. | Reserve new patient-disjoint data for independent confirmation. |
| 5–6 · Foundation models | [Frozen encoder benchmark](foundation-benchmark.md) compared ResNet50, ConvNeXt V2, DINOv2 and DINOv3. | RETFound checkpoint access was unavailable for that study. MedSigLIP has no reported benchmark here. |
| 7 · Uncertainty and referral | [Selective prediction](selective-prediction.md), [risk control](conformal-risk.md), [local and adaptive calibration](adaptive-conformal.md), [active selection](active-calibration.md), [SemiCP](semi-conformal.md) and [weighted conformal](weighted-conformal.md) form the current evaluation suite. | Choose and freeze the teacher and referral policy before the student study. |
| 8 · Out-of-distribution detection | [Modality, quality and acquisition probes](ood-distillation.md) compare six teacher scores and the frozen student features. | Test additional unsupported modalities and calibrate rejection thresholds on independent inputs. |
| 9 · Knowledge distillation | [Twenty Atto heads](ood-distillation.md) compare hard labels, soft targets, ordinal and feature matching, and explicit uncertainty supervision. [Twenty additional heads](oof-distillation.md) isolate held-out grade and uncertainty targets. [Severity-aware referral](severity-defer.md) learns from held-out student and teacher errors. [DeepDRiD](independent-validation.md) tests frozen referral policies. | Evaluate decisions per eye or patient and verify workload transfer. |
| 10 · Ablations | [Multi-view grading](multiview.md), [hierarchical consistency](hierarchy.md), [disagreement-aware referral](disagreement.md) and [external patient evaluation](patient-external.md) test supervision and routing at [matched workloads](../reports/distillation/matched80.csv). [Failure analysis](domain-failure.md) and [robust grading](robust-grading.md) examine field count, scale and interpolation. [Separate encoder schedules](encoder-specific.md) were evaluated on EyePACS and 500 new Tianjin patients. | Investigate grade-zero errors in the compact model and compare routing against uniform referral at the same workload. |
| 11 · Deployment | The [local demo](../README.md#local-demo) has ONNX inference and parity tests. | Assess quantization, latency, memory, calibration after export and monitoring for the selected student. |
| 12 · Research communication | The [experiment guide](../README.md#experiment-guide) links protocols, controls and results. | Consolidate the final research report and independent evaluation. |

## Next decision

Keep direct severity and patient-only referral as research comparators. With separate schedules, standalone Atto and DINOv3 had grade-zero recall of 2.58% and 79.84% on Tianjin. On EyePACS, both were below 17%. Test whether the compact model can preserve correct grade-zero decisions across acquisition conditions while tracking severe misses and overcalls. DeepDRiD, EyePACS and Tianjin have now informed the research. Reserve a fresh cohort with more severe patients for confirmation and keep the 697 APTOS Grouped v2 test images out of method selection.
