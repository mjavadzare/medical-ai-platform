# Diabetic retinopathy research roadmap

The current question is whether a model can keep its uncertainty estimates useful when the imaging population changes. The longer-term research question is whether a smaller student can preserve a teacher's ordinal grading, uncertainty and referral behavior under that shift. This is a proposed study. Its novelty and the performance of a distilled model remain open.

The numbers below refer to the original twelve-week plan. They indicate the intended order of work. Several engineering and evaluation tasks began early.

| Plan | Evidence in this repository | Open work |
|---|---|---|
| 1 · Data integrity | The [Grouped v2 audit](dataset.md) checked exact copies, reviewed 139 candidate pairs and isolated conflicting groups. [Inference](../modules/diabetic_retinopathy/inference/preprocessing.py) reads preprocessing from the checkpoint. | Patient independence remains unknown. |
| 2 · Reproducible baseline | Frozen manifests, split fingerprints, [baseline replay](shortcut-mitigation.md) and automated tests are in place. | MLflow and Hydra integration from the original plan remains open. |
| 3 · Ordinal grading | [CORAL, CORN, cost-sensitive and other losses](ordinal-severity.md) were evaluated across matched seeds. | Carry grade-specific failure checks into student evaluation. |
| 4 · External transfer | [IDRiD](external-validation.md), [single-source](domain-generalization.md), [multi-source](multisource.md) and [online adaptation](test-time-adaptation.md) cover multiple settings. IDRiD training images later contributed to multi-source training. | Reserve new patient-disjoint data for independent confirmation. |
| 5–6 · Foundation models | [Frozen encoder benchmark](foundation-benchmark.md) compared ResNet50, ConvNeXt V2, DINOv2 and DINOv3. | RETFound checkpoint access was unavailable for that study. MedSigLIP has no reported benchmark here. |
| 7 · Uncertainty and referral | [Selective prediction](selective-prediction.md), [risk control](conformal-risk.md), [local and adaptive calibration](adaptive-conformal.md), [active selection](active-calibration.md), [SemiCP](semi-conformal.md) and [weighted conformal](weighted-conformal.md) form the current evaluation suite. | Choose and freeze the teacher and referral policy before the student study. |
| 8 · Out-of-distribution detection | The shift studies compare grading and coverage on other retinal datasets. | Evaluate unsupported inputs, poor-quality fundus images and acquisition shifts separately. |
| 9 · Knowledge distillation | The teacher candidates and evaluation controls are available. | Train a lightweight student and test transfers of probabilities, ordinal targets, features and uncertainty. |
| 10 · Ablations | [Shortcut studies](shortcut-audit.md) and later comparisons include matched seeds and ablations. | Run student-specific ablations, including an independently trained student baseline. |
| 11 · Deployment | The [local demo](../README.md#local-demo) has ONNX inference and parity tests. | Assess quantization, latency, memory, calibration after export and monitoring for the selected student. |
| 12 · Research communication | The [experiment guide](../README.md#experiment-guide) links protocols, controls and results. | Consolidate the final research report and independent evaluation. |

## Next decision

After weighted calibration, prioritize a dedicated OOD benchmark before distillation. A domain classifier that distinguishes two retinal cohorts does not by itself identify unsupported inputs or ungradable images. Compare detectors at fixed operating points, then measure how much of the teacher's referral behavior survives compression. Keep the 697 APTOS Grouped v2 test images out of method selection. The external samples already used for comparisons cannot serve as fresh prospective evidence.
