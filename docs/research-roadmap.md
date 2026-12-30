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
| 10 · Ablations | [Multi-view grading](multiview.md), [hierarchical consistency](hierarchy.md), [disagreement-aware referral](disagreement.md) and [external patient evaluation](patient-external.md) test supervision and routing at [matched workloads](../reports/distillation/matched80.csv). [Failure analysis](domain-failure.md) and [robust grading](robust-grading.md) examine field count, scale and interpolation. [Separate encoder schedules](encoder-specific.md), [domain-robust distillation](domain-kd.md), [risk constraints](risk-kd.md) and [constrained referral](risk-defer.md) were evaluated on EyePACS and Tianjin. | The [group DRO comparison](dro-defer.md) added ODIR. Confirm with adjudicated grades and improve the underlying graders. |
| 11 · Deployment | The [local demo](../README.md#local-demo) has ONNX inference and parity tests. | Assess quantization, latency, memory, calibration after export and monitoring for the selected student. |
| 12 · Research communication | The [experiment guide](../README.md#experiment-guide) links protocols, controls and results. | Consolidate the final research report and independent evaluation. |

## Next decision

The [oracle analysis](oracle-defer.md), [grade-zero study](grade-zero.md) and [frozen representation diagnostics](representation.md) motivated [matched patient learning curves](label-efficient.md). The [risk-controlled follow-up](risk-adaptation.md) split a fixed target budget between fitting and calibration. Calibrating the decision threshold substantially reduced false zeros at the cost of grade-zero recall. The severe margin added little and the 5% severe conformal rule never enabled.

Keep joint risk KD with constrained referral as the reference. Evaluate a complete policy for unresolved patients at fixed referral capacity. Seek independent calibration data with enough adjudicated severe cases to evaluate group risk, retain a representative sample for overall calibration and investigate sensitivity to Tianjin sample selection.

DeepDRiD, EyePACS, Tianjin and the keyword-derived ODIR subset have informed the research. Use fresh bilateral data with adjudicated grades for confirmation and keep the 697 APTOS Grouped v2 test images out of method selection.
