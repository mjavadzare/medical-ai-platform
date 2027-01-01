# Medical AI Platform

[![Release](https://img.shields.io/badge/release-v1.2.0-176b54)](https://github.com/mjavadzare/medical-ai-platform/releases/tag/v1.2.0)
[![CI](https://github.com/mjavadzare/medical-ai-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mjavadzare/medical-ai-platform/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A research platform for grading diabetic retinopathy (DR) from retinal photographs. It combines a reproducible dataset audit, PyTorch training, model evaluation and a local FastAPI and Streamlit demo with ONNX Runtime and Grad-CAM++.

**For research and education only.** This project does not establish clinical safety or diagnostic performance in practice.

[Research roadmap](docs/research-roadmap.md) · [Validation results](#validation-results) · [Dataset audit](#dataset-audit) · [Reproduce the study](#getting-started) · [Run the demo](#local-demo) · [Historical benchmarks](#historical-benchmarks)

## Validation results

**How much does the frame around the retina influence the prediction?** In a [training-only audit](docs/shortcut-audit.md), an 8 × 8 outline of the retinal field alone achieved 0.929 out-of-fold AUROC for distinguishing grades 2–4 from grades 0–1. That association motivated two tests of prediction stability under changes to the background and scale.

We compared **86 configurations across five matched seeds** on the same 560 Grouped v2 validation images. The 430 fitted classifiers include the previous 250 ResNet50 heads and 180 new runs across four frozen encoders, including scale controls. The **697 test images remain reserved**. Repeated comparisons on one validation set limit what we can conclude about new data.

### Joint counterfactual consistency and fusion

Joint training of a lesion U-Net, a frozen DINOv3 encoder's adapter and a learned gate raised severe-case AUROC from 0.869 to 0.890 on EyePACS. At 20% referral, severe misses changed from 16.53% to 16.36% against original fusion on EyePACS, stayed at 57.14% on Tianjin and rose from 22.20% to 25.12% on ODIR. The joint model was less sensitive to local changes on all three sites. Changing both inputs increased score drift on EyePACS. Only EyePACS passed the decision criteria against constrained referral.

[Training and findings](docs/joint-fusion.md) · [Branch sensitivity chart](reports/joint_fusion/comparison.png) · [Aggregate results](reports/joint_fusion/comparison.json)

### Counterfactual lesion preservation

Under combined color, blur and compression stress, guarded consistency training reduced mean probability changes on annotated IDRiD tiles from 0.185 to 0.125. Ordinary augmentation reached 0.098. In paired samples of 64 patients per site, consistency increased fusion score drift on EyePACS and ODIR. At the previous 0.35 cutoff it recovered no additional severe cases on average across any main screen. Source selection retained constrained referral.

[Protocol and findings](docs/counterfactual.md) · [Stability chart](reports/counterfactual/comparison.png) · [Aggregate results](reports/counterfactual/comparison.json)

### Explicit lesion masks and artifact adjustment

At 20% referral, combining IDRiD lesion features with DINOv3 reduced severe misses from 18.51% to 16.53% on EyePACS and from 26.59% to 22.20% on ODIR. Tianjin remained at 57.14% with seven severe patients. The prespecified artifact-adjusted model passed only on EyePACS. Its score correlations with image appearance increased on all three sites. The simpler combination is exploratory.

[Study and limitations](docs/explicit-lesions.md) · [Paired changes](reports/explicit_lesions/comparison.png) · [Aggregate results](reports/explicit_lesions/comparison.json)

### High-resolution specialist for shared severe misses

With 20% referral, a local specialist trained on 200 DeepDRiD patients reduced the mean severe miss rate from 18.51% to 17.52% on EyePACS and from 26.59% to 25.85% on ODIR. Both paired intervals reached zero. No shared severe miss entered the constrained queue on Tianjin, where overcalls increased by 7.38 percentage points. Keep the original queue. The 512-pixel attention model improved severe AUROC over its 224-pixel counterpart on the main EyePACS screen, with no consistent benefit across sites. The model uses local contrasts with eye and patient labels. Lesion localization remains unverified.

[Specialist results](docs/lesion-specialist.md) · [Resolution and referral effects](reports/lesion_specialist/comparison.png) · [Aggregate results](reports/lesion_specialist/comparison.json)

### Severe rescue and expert routing on development patients

Both graders missed 96% of the severe cases missed by constrained referral on EyePACS, 100% on Tianjin and 88% on ODIR, based on five-seed totals. Source selection kept the previous 20% queue. An exploratory blend with direct promotion reduced severe misses by 1.82, 2.86 and 4.88 percentage points respectively, but increased overcalls by 3.81, 2.39 and 5.05 points. All exceeded the two-point allowance. Tianjin had seven severe patients and ODIR used keyword labels.

[Rescue and routing study](docs/severe-rescue.md) · [Paired effects](reports/severe_rescue/comparison.png) · [Aggregate results](reports/severe_rescue/comparison.json)

### Severe-case risk on previously unseen EyePACS patients

The primary policy retained constrained referral. Among 385 new severe patients, it assigned 7 grade zero and 82 a grade below 3. The respective simultaneous upper bounds were 3.89% and 26.11% against research limits of 5% and 20%. Neither active gate added a severe zero, but the sample was too small to establish the separate 1% limit. The joint criteria failed. This is a patient holdout from a familiar dataset without independent label adjudication.

[Risk limits and workload](docs/severe-validation.md) · [Upper bounds](reports/severe_validation/risk.png) · [Aggregate results](reports/severe_validation/comparison.json)

### Asymmetric risk and uncertainty in the cascade

With 200 local labels and the same 20% referral queue, the selected policy improved grade-zero recall over constrained referral by 1.80, 2.57 and 1.81 percentage points on EyePACS, Tianjin and ODIR. It reduced mean asymmetric cost but added severe-to-zero errors on all three main cohorts. Compared with the prior agreement gate, these extra decisions fell from 8 to 1 on EyePACS and 5 to 1 on Tianjin, and rose from 0 to 2 on ODIR across 50 repeated runs per site. The reference remains unchanged.

[Decision rules and ablations](docs/asymmetric-cascade.md) · [Comparison chart](reports/asymmetric_cascade/comparison.png) · [Aggregate results](reports/asymmetric_cascade/comparison.json)

### Five-grade cascade at fixed referral capacity

Requiring two Atto heads to agree before accepting grade zero improved grade-zero recall by 0.80, 2.87 and 1.77 percentage points on EyePACS, Tianjin and ODIR. The cascade graded every patient and preserved the previous 20% referral queue. Weighted cost fell on all three sites, but more patients with grades 3–4 received grade zero on EyePACS and Tianjin. Only ODIR passed every research criterion. The original joint risk KD system with constrained referral remains the reference.

[Complete decisions and limitations](docs/risk-cascade.md) · [Paired differences](reports/risk_cascade/paired.png) · [Aggregate results](reports/risk_cascade/comparison.json)

### Risk-controlled adaptation with limited labels

With 200 labels per fit, a DINOv3 head trained on 100 patients and calibrated on 100 recognized 19.55% of grade-zero patients on EyePACS, 13.65% on Tianjin and 26.25% on ODIR. Spending all 200 labels on calibrating the source achieved 18.25%, 18.60% and 16.54%. Average false-zero rates for both rules were below 10% on these main samples. Some repeats exceeded the target. A separate 5% severe conformal rule never enabled because each calibration set contained fewer than 19 severe patients. The experiment leaves cases without a zero call unresolved.

[Decision errors and limitations](docs/risk-adaptation.md) · [Recall and risk chart](reports/risk_adaptation/tradeoffs.png) · [Aggregate results](reports/risk_adaptation/comparison.json)

### Label-efficient domain adaptation

With 50 labeled patients per fit, anchoring a DINOv3 classifier to its DeepDRiD weights improved grade-zero AUROC by 0.064 on Tianjin and 0.071 on ODIR. The EyePACS difference was 0.008 with a paired interval spanning zero. Strict Tianjin showed the opposite direction. On EyePACS, joint training with 200 labels reached 0.712 AUROC but assigned zero to 30.33% of severe cases at the fixed threshold. The five-grade referral policy remains unchanged.

[Learning curves and decision errors](docs/label-efficient.md) · [Six-panel comparison](reports/label_efficient/curves.png) · [Aggregate results](reports/label_efficient/comparison.json)

### Frozen representation diagnostics

With frozen DINOv3 features, a local five-fold linear probe ranked grade zero versus grades 1–4 at AUROC 0.764 on EyePACS and 0.770 on ODIR. The corresponding DeepDRiD-trained probes scored 0.673 and 0.616. Equalizing training counts reduced the EyePACS gap to about 0.008. The local advantage reversed on the strict Tianjin subset. Both encoders retained similar effective rank across the main samples while allowing nearly perfect dataset identification among grade-zero patients. Local probes use target labels and are exploratory.

[Probe results and limitations](docs/representation.md) · [Paired AUROC differences](reports/representation/gaps.png) · [UMAP by cohort and grade](reports/representation/umap.png)

### Grade-zero failure analysis

The joint risk KD system with 20% risk-constrained referral recognized 22.82% of grade-zero patients on EyePACS, 22.09% on Tianjin and 16.28% on ODIR. A decision adjustment selected on DeepDRiD recovered 7.51–10.69 percentage points but raised the fraction of grades 1–4 incorrectly assigned zero by 3.97–5.97 points. The adjustment exceeded the two-point allowance on every main cohort. The original decision rule remains in place.

[Thresholds and ranking](docs/grade-zero.md) · [Error distribution and tradeoffs](reports/grade_zero/failures.png) · [Paired estimates](reports/grade_zero/comparison.json)

### Oracle referral and complementarity

With joint risk KD and 20% referral, perfect selection between two frozen graders could remove 16.04% of risk-constrained cost on EyePACS, 15.48% on Tianjin and 16.64% on ODIR. Both graders gave wrong exact grades in 61.55% of EyePACS cases and 60.70% of ODIR cases. On Tianjin, most DINOv3-only correct grades were grade zero and the referral limit left many opportunities unused. The oracle uses the true label to estimate an optimistic bound.

[Cost breakdown and comparisons](docs/oracle-defer.md) · [Complementarity chart](reports/oracle_defer/decomposition.png) · [Grade profiles](reports/oracle_defer/profiles.csv)

### Distributionally robust learning to defer

At 20% referral with joint risk KD, group DRO lowered worst-group cost from 1.5049 to 1.4488 on 1,485 new ODIR patients with keyword-derived grades. This averaged one fewer severe miss and 15.6 more severe overcalls. Mean cost rose slightly on ODIR, EyePACS and Tianjin compared with risk-constrained referral. The prespecified comparison failed on all three. Exact-grade error remained above 73% on each cohort.

[Results and limitations](docs/dro-defer.md) · [Paired differences](reports/dro_defer/differences.png) · [Screening audit](reports/dro_defer/audit.json)

### Risk-constrained learning to defer

At 20% referral to DINOv3, the new router lowered combined KD cost from 0.7891 to 0.7811 on EyePACS and from 0.7760 to 0.7504 on Tianjin. It reduced severe overcalls only on EyePACS, so the primary comparison failed the two-site criterion. The joint risk KD student met both numerical criteria in a secondary comparison. Tianjin had only seven severe patients.

[Paired results and source constraints](docs/risk-defer.md) · [Risk and coverage](reports/risk_defer/coverage.png) · [Per-seed comparisons](reports/risk_defer/runs.csv)

### Risk-constrained knowledge distillation

The joint training penalty reduced severe overcalls on EyePACS and Tianjin. On EyePACS, standalone Atto averaged 32 fewer overcalls and 2.2 more severe misses than combined distillation. The upper 95% endpoint for the increase in miss rate reached 3.14 percentage points, above the prespecified two-point limit. Decisions on Tianjin’s seven severe patients were unchanged within each seed.

[Training limits and external results](docs/risk-kd.md) · [Paired comparisons](reports/risk_kd/comparison.png) · [Error transitions](reports/risk_kd/transitions.json)

### Domain-robust knowledge distillation

Against encoder-specific training, standalone Atto cost fell from 0.8470 to 0.7872 on EyePACS and from 0.8768 to 0.8440 on Tianjin. All five seeds improved on both cohorts. On EyePACS the student missed 21.8 fewer severe patients on average and incorrectly graded 209.4 more patients as severe. The uncertainty gap from DINOv3 widened on both cohorts. Both datasets informed the design.

[Training and results](docs/domain-kd.md) · [Paired changes](reports/domain_kd/comparison.png) · [Per-seed runs](reports/domain_kd/runs.csv)

### Encoder-specific training on two cohorts

Atto received more frame changes and DINOv3 received more interpolation changes. Under patient-only referral, weighted cost on 500 new Tianjin patients fell from 0.8364 with shared geometry to 0.8176. The paired 95% interval for the difference included zero (−0.0392 to +0.0016). Only seven patients had grades 3–4. On EyePACS, both schedules cost 0.8330 with different error patterns.

[Results and referral limits](docs/encoder-specific.md) · [Paired comparisons](reports/encoder_specific/comparison.png) · [Screening audit](reports/encoder_specific/audit.json)

### Robust grading across image transformations

**Can training on altered images reduce the EyePACS failure?** With the same 458 referrals, mixed augmentation with consistency increased grade-zero recall from 10.86% to 14.70%. Severe misses declined from 42.0 to 33.4, while overcalls increased from 256.6 to 327.4. Frame geometry alone reached 18.18% recall under patient-only referral. EyePACS informed the design and most grade-zero cases still received the wrong grade.

[Results and tradeoffs](docs/robust-grading.md) · [Comparison chart](reports/robust_grading/comparison.png) · [Per-seed runs](reports/robust_grading/comparison.csv)

### Domain shift failure analysis

**How much of the EyePACS failure came from having one image per eye?** On DeepDRiD, patient-only grade-zero recall fell from 98.7% with two fields to 94.0% with one. It was 10.9% on EyePACS. Both frozen graders misclassified the same 78.0% of grade-zero patients there. A separate resizing experiment showed sensitivity to resampling, but the cause of the full gap remains open.

[Field and image experiments](docs/domain-failure.md) · [Shared errors](reports/domain_failure/comparison.png) · [All field comparisons](reports/domain_failure/runs.csv)

### External evaluation of patient-only referral

**Patient-only referral lowered weighted cost slightly on EyePACS, but exact grade error reached 81.11%.** With 458 of 2,288 patients referred, cost fell from 0.8928 to 0.8845 against direct severity referral. The paired 95% interval for the difference was −0.0150 to −0.0016. The stricter overlap screen gave an inconclusive difference. Only 10.9% of grade-zero patients were graded correctly. The next priority is to investigate this transfer failure.

[Study and limitations](docs/patient-external.md) · [Paired intervals](reports/patient_external/comparison.png) · [Confusion matrices](reports/patient_external/confusion.json)

### Disagreement-aware learning to defer

**Should a patient move up the referral queue when the eye and patient grades disagree?** On the same 100 DeepDRiD patients, the learned disagreement score changed 6.6 of 20 referrals on average. Severe undercalls rose from 6.0 to 7.2 among 30 severe patients. Weighted cost rose from 0.530 to 0.598 per patient, with a paired 95% interval of −0.038 to +0.132 for the change. Direct severity referral remains the reference.

[Results and referral changes](docs/disagreement.md) · [Paired intervals](reports/disagreement/comparison.png) · [Per-seed results](reports/disagreement/runs.csv)

### Hierarchical consistency learning

**Does making the eye and patient grades agree reduce missed cases?** With 20 of 100 patients referred to DINOv3, the primary consistency loss reduced observed severity disagreements from 7 to 6. The paired 95% interval for the change spanned −4.0 to +1.2 percentage points. Severe undercalls rose from 6.0 to 7.2 among 30 severe patients. The previous joint model remains the reference for this reused DeepDRiD cohort.

[Results and decision analysis](docs/hierarchy.md) · [Comparison chart](reports/hierarchy/comparison.png) · [Per-seed results](reports/hierarchy/runs.csv)

### Multi-view and patient-level grading

**What changes when the model learns from both eyes?** On the same 100 DeepDRiD evaluation patients, the Atto patient head reduced mean absolute grade error from 0.450 to 0.386 versus averaging both views per eye. The paired 95% interval for the difference included zero. Severe undercalls increased from 8.0 to 9.2 among 30 severe patients. This exploratory follow-up added 200 local training patients. The earlier image-level results use a different outcome.

[Eye and patient results](docs/multiview.md) · [Grading chart](reports/multiview/comparison.png) · [Referral unit comparison](reports/multiview/referral_unit.json)

### Independent external validation

**Did severity-aware referral generalize?** On 400 DeepDRiD images from 100 patients, the learned policy reduced mean system cost from 1.0110 to 0.9255 at 80 referrals. The paired difference was −0.0855 with a 95% patient bootstrap interval of −0.1320 to −0.0380. A direct severity score reduced severe undercalls further but made more total grade errors than learned referral. Even the lowest observed grade error was 50.55%. The fallback was DINOv3.

[External validation](docs/independent-validation.md) · [Cohort audit](reports/independent/audit.json) · [Comparison chart](reports/independent/comparison.png) · [Per-seed results](reports/independent/runs.csv)

### Severity-aware learning to defer

**Which grades should the student hand to a larger model?** At about 20% referral, the learned router reduced system-wide severe undercalls from 2.2 to 1.2 on Messidor-2 and from 50 to 42 on DDR compared with low-confidence referral. The primary Messidor-2 interval for weighted cost included zero. A simple severity score reached 1.0 and 39 undercalls. These are five-seed averages with DINOv3 as the fallback. Human review was unavailable.

[Study and limitations](docs/severity-defer.md) · [Budget curves](reports/defer/capacity.png) · [All policy runs](reports/defer/runs.csv)

### Out-of-fold uncertainty transfer

**Did held-out teacher predictions help at the same review workload?** We cross-fitted 25 teacher heads and trained 20 additional Atto students. On Messidor-2, replacing only the uncertainty target reduced error among 172 accepted images from 35.70% to 35.35%. The paired 95% interval for the change spanned −1.63 to +1.74 percentage points. On DDR, AURC improved from 0.5857 to 0.5620 while accepted severe undercalls rose from 33.6 to 36.4 per seed on average.

[Results and limitations](docs/oof-distillation.md) · [Paired comparisons](reports/oof/comparison.png) · [All runs](reports/oof/runs.csv)

### OOD detection and uncertainty transfer

**Can a smaller student preserve the teacher's review decisions?** We trained 20 heads on frozen ConvNeXt V2 Atto features using five matched seeds. On DDR, explicit uncertainty transfer raised agreement with the DINOv3 teacher from 72.4% to 78.7% at source thresholds. That gain disappeared when both students retained 172 images. On Messidor-2, the uncertainty head ranked grading errors worse than soft distillation in all five seeds.

| Model | Messidor-2 macro F1 | Error AURC ↓ | DDR macro F1 | Error AURC ↓ |
|---|---:|---:|---:|---:|
| Teacher | 0.4553 | 0.2543 | 0.3037 | 0.5422 |
| Hard labels | 0.2808 | 0.3225 | 0.2639 | 0.6559 |
| Soft distillation | 0.3261 | 0.2561 | 0.2996 | 0.6052 |
| Ordinal and feature matching | 0.3324 | 0.2629 | 0.3062 | 0.5921 |
| Explicit uncertainty transfer | 0.3061 | 0.2922 | 0.3000 | 0.5857 |

The teacher's 10-nearest-neighbor detector flagged all 60 ungradable DDR images and 83 of 215 gradable DDR images. The student detector flagged 58 and 86, respectively. Both used thresholds fixed on APTOS. No new detector or student was deployed.

[Results and controls](docs/ood-distillation.md) · [Teacher detection](reports/ood/teacher.json) · [Student runs](reports/distillation/grading.csv) · [Comparison chart](reports/distillation/comparison.png)

### Weighted conformal prediction under distribution shift

**Can 100 unlabeled target images restore 90% coverage?** With the DINOv3 source GroupDRO ensemble, weighting APTOS calibration scores by estimated odds in prediction space reduced coverage on both screened cohorts. Using image embeddings returned all five grades for 100% of Messidor-2 and 96.3% of DDR images.

| Calibration | Target labels | Messidor-2 coverage | Mean grades | DDR coverage | Mean grades |
|---|---:|---:|---:|---:|---:|
| APTOS only | 0 | 86.3% | 2.11 | 60.1% | 1.83 |
| Weighted by probabilities | 0 | 82.0% | 1.69 | 55.4% | 1.63 |
| Weighted by embeddings | 0 | 100.0% | 5.00 | 98.2% | 4.88 |
| Local random sample | 20 | 90.7% | 2.45 | 91.1% | 3.32 |

The probability-based method increased the average absolute gap from target in all 12 screened model–cohort comparisons. [Paired results and limitations](docs/weighted-conformal.md) · [All operating points](reports/weighted_conformal/summary.csv) · [Coverage and weight diagnostics](reports/weighted_conformal/comparison.png)

### Semi-supervised conformal prediction

**Did 80 unlabeled predictions help when only 20 grades were available?** On the screened DINOv3 source GroupDRO samples, SemiCP returned slightly smaller sets but missed more reference grades than calibration on the same 20 labels alone.

| Policy | Messidor-2 coverage | Mean grades | DDR coverage | Mean grades |
|---|---:|---:|---:|---:|
| Random 20 | 90.7% | 2.45 | 91.1% | 3.32 |
| Active 20 | 90.9% | 2.49 | 91.1% | 3.33 |
| SemiCP, 20 labeled + 80 unlabeled | 88.6% | 2.32 | 89.1% | 3.29 |
| Random 50 | 89.6% | 2.33 | 90.2% | 3.26 |

Across six ensembles and two screened cohorts, none of the 12 comparisons matched random 50 on both mean absolute distance from the 90% target and set size. [Results and limitations](docs/semi-conformal.md) · [Matched comparisons](reports/semi_conformal/paired.csv) · [Chart](reports/semi_conformal/comparison.png)

### Active learning for calibration

**Could 20 actively chosen labels replace 50 random labels?** We tested six frozen ensembles on matched splits of Messidor-2 and DDR. Across all 12 screened comparisons, the active policy never matched random 50 on both proximity to 90% coverage and mean set size. On DINOv3 source GroupDRO, active selection helped DDR at an equal budget of 20 labels. The improvement did not carry over to Messidor-2.

| Selection | Messidor-2 mean absolute gap | Mean grades | DDR mean absolute gap | Mean grades |
|---|---:|---:|---:|---:|
| Random 20 | 5.30 pp | 2.45 | 6.09 pp | 3.32 |
| Active 20 | 5.48 pp | 2.49 | 4.64 pp | 3.33 |
| Random 50 | 3.94 pp | 2.33 | 3.80 pp | 3.26 |

The gap averages the absolute distance from 90% coverage in percentage points across 30 overlapping splits. [Methods and results](docs/active-calibration.md) · [Paired differences](reports/active_calibration/paired.csv) · [Comparison chart](reports/active_calibration/comparison.png)

### Adaptive conformal prediction and local calibration

**How much did local labels help?** With 50 local labels, DINOv3 source GroupDRO reached 90.2% set coverage on screened DDR, up from 60.1% using APTOS thresholds on the same evaluation images. The average set grew from 1.83 to 3.26 of five grades. The classifier stayed frozen.

| LAC at a 90% target | Messidor-2 coverage | Mean grades | DDR coverage | Mean grades |
|---|---:|---:|---:|---:|
| APTOS thresholds | 86.3% | 2.11 | 60.1% | 1.83 |
| 50 local labels | 89.6% | 2.33 | 90.2% | 3.26 |
| Rolling window | 90.4% | 2.38 | 89.9% | 3.23 |
| Adaptive conformal inference | 90.5% | 2.42 | 90.2% | 3.26 |

These are 30 overlapping random splits per screened cohort. Both online methods start with 50 labels and receive another after each prediction. The local 20% error rule accepted no predictions on this model, even with 100 calibration labels. [Design and results](docs/adaptive-conformal.md) · [Six ensembles](reports/adaptive_conformal/summary.csv) · [Coverage and set size](reports/adaptive_conformal/comparison.png)

### Conformal prediction and risk control

**Do APTOS thresholds transfer to new datasets?** On the static DINOv3 source GroupDRO ensemble, 90% LAC sets contained the reference grade for 87.4% of Messidor-2 images and 59.6% of balanced DDR images. We evaluated two separate referral policies on the same images.

| Policy | Messidor-2 (350 images) | Balanced DDR (250 images) |
|---|---|---|
| Confidence, 20% error target | 290 referred, 10/60 accepted grades wrong | 152 referred, 50/98 accepted grades wrong |
| CRC, 10% severe miss target | 42 referred, 0/22 severe cases kept with a low grade | 26 referred, 28/100 severe cases kept with a low grade |

These are simulated referrals. The APTOS thresholds gave no reliable external guarantee. [Results and limitations](docs/conformal-risk.md) · [All operating points](reports/conformal/summary.csv) · [Comparison chart](reports/conformal/comparison.png)

### Uncertainty learning and selective prediction

**Can the model flag its own grading errors?** We compared five referral rules across 30 model and adaptation combinations. We used 280 APTOS validation images to train error predictors and a disjoint 280 to set thresholds. On the static DINOv3 source GroupDRO ensemble, ranking by confidence matched or outperformed the learned predictor on both external samples.

| Target | Error without referral | Confidence at 80% retention | Entropy at 80% | Learned at 80% |
| --- | ---: | ---: | ---: | ---: |
| Messidor-2 | 37.1% | 32.9% | 33.2% | 33.6% |
| Balanced DDR | 64.8% | 59.5% | 59.0% | 64.0% |

These are exact-grade error rates at matched coverage. Actual coverage shifted when we transferred the thresholds from APTOS. On Messidor-2, confidence retained 66.9% of images and the learned rule retained 91.7%. Referrals were simulated. The service remains unchanged.

[Ranking, calibration and severe undercalls](docs/selective-prediction.md) · [All operating points](reports/selective/summary.csv) · [Risk–coverage curves](reports/selective/comparison.png)

### Online test-time adaptation

We replayed six frozen models using five training seeds and five shuffled orders. Each batch was scored before unlabeled updates could affect subsequent predictions. We compared four adaptation methods against the [previous static benchmark](docs/multisource.md).

| Model and update | Messidor-2 macro F1 before → after | Balanced DDR macro F1 before → after |
| --- | ---: | ---: |
| DINOv3 · source GroupDRO · mean alignment | 0.4390 → 0.4189 | 0.3015 → 0.3472 |
| ResNet50 · source GroupDRO · diagonal alignment | 0.2135 → 0.3586 | 0.2365 → 0.2906 |
| DINOv3 · views + width GroupDRO · diagonal alignment | 0.2888 → 0.2941 | 0.3678 → 0.3769 |

The primary DINOv3 mean-alignment change on Messidor-2 was −0.0202 (paired 95% interval −0.0667 to +0.0577). On DDR, the highest observed macro F1 came with lower sensitivity for grades 3–4 (53.40% → 45.44%). These are exploratory results on previously studied targets. Serving remains unchanged.

[Order effects and severity analysis](docs/test-time-adaptation.md) · [83 static and 24 adapted configurations](reports/test_time_adaptation/summary.csv) · [Chart](reports/test_time_adaptation/comparison.png)

### Multi-source domain generalization

We combined 2,229 APTOS training images with 405 cleaned IDRiD training images. We then evaluated **83 configurations across five seeds** on two held-out targets. IDRiD changed roles for this experiment. Its earlier external scores do not apply to these new heads.

| Method | Messidor-2 macro F1 (350 images) | Balanced DDR macro F1 (250 images) |
| --- | ---: | ---: |
| ResNet50 · width GroupDRO | 0.1976 | 0.1985 |
| ResNet50 · source GroupDRO | 0.2135 | 0.2365 |
| DINOv3 · width GroupDRO | 0.3059 | 0.3057 |
| DINOv3 · views + width GroupDRO | 0.2888 | **0.3678** |
| DINOv3 · pooled | 0.3924 | 0.3003 |
| DINOv3 · source GroupDRO | **0.4390** | 0.3015 |

The primary ResNet50 gain on Messidor-2 was uncertain (paired difference +0.0159, 95% interval −0.0240 to +0.0632). DINOv3 source GroupDRO had the highest Messidor-2 macro F1, but its grade ≥3 sensitivity was 54.55% versus 80.91% for pooling at their respective locked thresholds. The DDR sample showed no comparable macro F1 gain for DINOv3. No deployed model changed.

Messidor-2 images were kindly provided by the Messidor program partners and LaTIM laboratory. The study uses third-party grades. DDR is a grade-balanced stress test.

[Study and limitations](docs/multisource.md) · [All 83 methods (CSV)](reports/multisource/summary.csv) · [Paired intervals](reports/multisource/comparison.png)

### Single-source domain generalization

**More stable predictions under framing edits did not guarantee better external grading.** We fit projections using APTOS training images only. Removing the combined width, background and scale directions reduced drift in all four matched comparisons. All four also lost macro F1 on IDRiD.

| ResNet50 with GroupDRO | APTOS drift (pp) ↓ | IDRiD macro F1 | IDRiD sensitivity ≥3 | IDRiD specificity ≥3 |
| --- | ---: | ---: | ---: | ---: |
| Original features | 8.64 | 0.4460 | 68.29% | 87.55% |
| Joint projection | 7.23 | 0.4093 | 41.84% | 94.42% |
| Random projection control | 8.61 | 0.4484 | 72.89% | 86.82% |

The primary paired macro F1 change was −0.0367 (95% interval −0.0737 to −0.0014). The 20 configurations include three repeated controls and 17 additions to the earlier 86. This follow-up reuses IDRiD after the first benchmark, so the results are exploratory. No model was replaced.

[Study and error analysis](docs/domain-generalization.md) · [All 103 configurations (CSV)](reports/domain_generalization/summary.csv) · [Matched comparison chart](reports/domain_generalization/comparison.png)

### Initial external validation on IDRiD

We evaluated all 430 frozen classifiers on **507 IDRiD images** after duplicate review. No external fitting or threshold adjustment was performed. Every configuration lost five-grade macro F1. The rank correlation between internal and external macro F1 was 0.285.

| Configuration | APTOS validation macro F1 | IDRiD macro F1 |
| --- | ---: | ---: |
| ResNet50 · GroupDRO on originals (η = 0.05) | 0.6130 | **0.4460** |
| ResNet50 · mixed + consistency | 0.5993 | 0.4010 |
| DINOv3 class token · mixed + cost-sensitive | 0.6357 | 0.3598 |
| DINOv2 patch mean · width weighting | **0.6415** | 0.3047 |

GroupDRO's lead is exploratory. The internally selected DINOv3 model reached 80.26% sensitivity for grades 3–4 on IDRiD, but specificity fell from 95.11% internally to 78.93% externally. The paired 95% interval for its external macro F1 difference from ResNet50 mixed + consistency included zero (−0.0881 to +0.0011).

[External results and reproduction](docs/external-validation.md) · [All 86 configurations (CSV)](reports/external/idrid/summary.csv) · [Comparison chart](reports/external/idrid/comparison.png)

### Foundation model benchmark on APTOS

**DINOv3 ViT-S/16 with the class token and cost-sensitive training** is the new research reference under the [prespecified criteria](docs/foundation-protocol.md). It reduced mean probability drift for grades 2–4 by 37% relative to the earlier ResNet50 reference. The paired 95% interval for drift reduction excluded zero. The interval for the macro F1 change included zero. The serving model remains unchanged.

| Configuration | Macro F1 ↑ | Average precision for grades 3–4 ↑ | Worst-group recall ↑ | Drift for grades 2–4 (pp) ↓ |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 · mixed + consistency | 0.5993 | 0.6960 | 25.00% | 4.47 |
| ResNet50 · mixed + cost-sensitive | 0.6085 | 0.6999 | 31.10% | 4.42 |
| DINOv2 patch mean · width weighting | **0.6415** | 0.7185 | **37.50%** | 5.07 |
| DINOv3 class token · mixed + cost-sensitive | 0.6357 | 0.7368 | 32.50% | **2.82** |

[Full comparison and CPU timings](docs/foundation-benchmark.md) · [Aggregate results](reports/shortcut_mitigation/foundation/comparison.json)

![Macro F1 by frozen encoder and paired changes from ResNet50](reports/shortcut_mitigation/foundation/comparison.png)

### Earlier ResNet50 experiments on ordinal grading and severity

The [50-method comparison](docs/ordinal-severity.md) evaluates both grade error and detection of grades 3–4. **Paired CDF²** gave the highest observed average precision for grades 3–4 (0.7089). Its paired difference from the cross-entropy reference was +0.0130 (95% interval −0.0064 to +0.0362). **Paired CORN** reduced drift at both grade boundaries but lost macro F1. No new method passed all [replacement criteria](docs/ordinal-protocol.md).

| Method | Mean absolute grade error ↓ | Average precision for grades 3–4 ↑ | Drift for grades 3–4 (pp) ↓ |
| --- | ---: | ---: | ---: |
| Width weighting | **0.2725** | 0.6945 | 7.98 |
| Mixed + consistency with cross-entropy | 0.2857 | 0.6960 | 3.64 |
| Mixed + consistency with cost-sensitive loss | 0.2811 | 0.6999 | 3.85 |
| Mixed + consistency with CDF² | 0.2961 | **0.7089** | 3.82 |
| Mixed + consistency with CORN | 0.2961 | 0.6867 | **3.16** |

[Paired differences and intervals](reports/shortcut_mitigation/ordinal/comparison.png) · [All results (JSON)](reports/shortcut_mitigation/ordinal/comparison.json)

### Earlier shortcut and subgroup experiments

| Selected method | Macro F1 ↑ | AUROC ↑ | Worst-group recall ↑ | Drift (pp) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Linear baseline | 0.5982 | 0.9727 | 22.63% | 7.49 |
| Background augmentation | **0.6149** | 0.9714 | 31.58% | 6.01 |
| Mixed augmentation + consistency | 0.5993 | 0.9713 | 25.00% | **4.47** |
| Conditional adversary, mixed, 5 steps, λ = 0.20 | 0.5853 | 0.9680 | 12.50% | 4.99 |
| Equal group weights, original images | 0.6102 | 0.9712 | **36.84%** | 8.12 |
| GroupDRO, original images, η = 0.05 | 0.6130 | 0.9696 | 33.33% | 8.64 |
| Equal group weights, mixed + consistency | 0.5967 | 0.9694 | 33.68% | 5.00 |

Mixed augmentation with consistency regularization reduced drift by **40.3%** relative to baseline. Equal group weights on original images gave the highest observed worst-group recall, with more drift. Each adaptive GroupDRO run scored below its matched fixed control on worst-group recall, but all four paired 95% intervals for the difference included zero.

- **Macro F1** averages F1 across the five grades. **AUROC** uses the summed probability of grades 2–4.
- **Worst-group recall** takes the lowest exact-grade recall across ten groups for each seed, then averages over seeds. Each grade has two retinal field width groups, <190 px and ≥190 px. The smallest group has eight images.
- **Drift** averages the mean absolute change in the probability of grades 2–4 across two tests, in percentage points. One fills the exterior with gray level 96 on 530 eligible images. The other shrinks all 560 images to 196 × 196 on a black 224 × 224 canvas, which can also change fine detail.

![Validation recall by grade and retinal field width alongside worst-group recall and drift](reports/shortcut_mitigation/groupdro/comparison.png)

[All 34 methods and paired intervals](docs/groupdro.md) · [Per-seed metrics and counts (JSON)](reports/shortcut_mitigation/groupdro/comparison.json)

### Experiment guide

| Question | Results | Study design or figure |
| --- | --- | --- |
| What can the outline alone predict? | [Shortcut audit](docs/shortcut-audit.md) | [Audit figure](reports/shortcut_audit/summary.png) |
| Can augmentation stabilize predictions? | [Linear baselines and consistency](docs/shortcut-mitigation.md) | [Mitigation](docs/mitigation-protocol.md) |
| Can an independent probe still recover field width? | [Gradient reversal](docs/gradient-reversal.md) | [GRL](docs/grl-protocol.md) |
| Does giving the adversary more updates help? | [Alternating optimization](docs/multistep-adversary.md) | [Multi-step](docs/multistep-protocol.md) |
| What changes when the adversary knows the grade? | [Conditional debiasing](docs/conditional-debiasing.md) | [Conditional](docs/conditional-protocol.md) |
| Can adaptive weights improve the weakest group? | [GroupDRO and fixed controls](docs/groupdro.md) | [GroupDRO](docs/groupdro-protocol.md) |
| Does ordinal supervision improve detection of grades 3–4? | [Ordinal and severity-aware learning](docs/ordinal-severity.md) | [Ordinal protocol](docs/ordinal-protocol.md) |
| Does a different frozen encoder improve grading and stability? | [Foundation model benchmark](docs/foundation-benchmark.md) | [Encoder protocol](docs/foundation-protocol.md) |
| How well do the models and cutoffs transfer to IDRiD? | [External validation](docs/external-validation.md) | [Protocol and duplicate review](docs/external-protocol.md) |
| Does removing framing directions improve transfer? | [Domain generalization](docs/domain-generalization.md) | [Source-only protocol](docs/domain-generalization-protocol.md) |
| How well does training on two datasets transfer to other populations? | [Multi-source results](docs/multisource.md) | [Multi-source protocol](docs/multisource-protocol.md) |
| Do updates from earlier unlabeled images improve later predictions? | [Online adaptation](docs/test-time-adaptation.md) | [Stream protocol](docs/test-time-adaptation-protocol.md) |
| Which predictions should be flagged for review? | [Selective prediction](docs/selective-prediction.md) | [Uncertainty protocol](docs/selective-protocol.md) |
| Do coverage and risk targets transfer across datasets? | [Conformal prediction and risk control](docs/conformal-risk.md) | [Conformal protocol](docs/conformal-protocol.md) |
| How much do local labels and online feedback help? | [Adaptive conformal prediction](docs/adaptive-conformal.md) | [Local calibration protocol](docs/adaptive-conformal-protocol.md) |
| Can targeted selection reduce the labeling budget? | [Active learning for calibration](docs/active-calibration.md) | [Selection protocol](docs/active-calibration-protocol.md) |
| Can unlabeled images improve calibration? | [Semi-supervised conformal prediction](docs/semi-conformal.md) | [SemiCP protocol](docs/semi-conformal-protocol.md) |
| Can reweighting work without target grades? | [Weighted conformal prediction](docs/weighted-conformal.md) | [Shift protocol](docs/weighted-conformal-protocol.md) |
| Can a compact model preserve uncertainty and detect unsupported images? | [OOD and distillation](docs/ood-distillation.md) | [Transfer protocol](docs/ood-distillation-protocol.md) |
| Do held-out teacher targets reduce errors at equal capacity? | [Out-of-fold transfer](docs/oof-distillation.md) | [OOF protocol](docs/oof-protocol.md) |
| When does delegating a grade to the teacher reduce weighted error? | [Severity-aware deferral](docs/severity-defer.md) | [Deferral protocol](docs/severity-defer-protocol.md) |
| Does the frozen referral policy transfer to a new cohort? | [Independent external validation](docs/independent-validation.md) | [DeepDRiD protocol](docs/independent-protocol.md) |
| Can two views per eye and a joint patient head improve grading? | [Multi-view grading](docs/multiview.md) | [Patient protocol](docs/multiview-protocol.md) |
| Can eye and patient grades agree without increasing missed cases? | [Hierarchical consistency](docs/hierarchy.md) | [Consistency protocol](docs/hierarchy-protocol.md) |
| Can disagreement identify patients who benefit from referral? | [Disagreement-aware referral](docs/disagreement.md) | [Referral protocol](docs/disagreement-protocol.md) |
| Does the patient-only router transfer to a new source? | [External patient evaluation](docs/patient-external.md) | [External protocol](docs/patient-external-protocol.md) |
| Why did grade-zero recall fall on EyePACS? | [Domain shift analysis](docs/domain-failure.md) | [Field protocol](docs/domain-failure-protocol.md) and [image stress test](docs/domain-stress-plan.md) |
| Does paired training improve transfer and robustness to resizing? | [Robust grading](docs/robust-grading.md) | [Training protocol](docs/robust-grading-protocol.md) |
| Do separate schedules help Atto and DINOv3 transfer? | [EyePACS and Tianjin](docs/encoder-specific.md) | [Training and evaluation plan](docs/encoder-specific-protocol.md) |
| Can Atto preserve DINOv3 decisions under imaging changes? | [Domain-robust distillation](docs/domain-kd.md) | [Distillation protocol](docs/domain-kd-protocol.md) |
| Can we reduce severe overcalls without increasing misses beyond tolerance? | [Risk-constrained distillation](docs/risk-kd.md) | [Risk limits and evaluation](docs/risk-kd-protocol.md) |
| Can referral control severe errors at a fixed workload? | [Risk-constrained referral](docs/risk-defer.md) | [Training and test criteria](docs/risk-defer-protocol.md) |
| Does worst-group training improve referral across populations? | [Group DRO referral](docs/dro-defer.md) | [Three-cohort protocol](docs/dro-defer-protocol.md) |
| How much error could perfect referral remove? | [Oracle and complementarity](docs/oracle-defer.md) | [Matched workload protocol](docs/oracle-defer-protocol.md) |
| Why are patients with grade zero assigned higher grades? | [Grade-zero analysis](docs/grade-zero.md) | [Decision and transfer protocol](docs/grade-zero-protocol.md) |
| How much grade information transfers across sites? | [Frozen feature analysis](docs/representation.md) | [Probe and geometry protocol](docs/representation-protocol.md) |
| How many local labels help grade-zero ranking? | [Adaptation and learning curves](docs/label-efficient.md) | [Patient budgets and paired comparison](docs/label-efficient-protocol.md) |
| How should labels be split between adaptation and calibration? | [Risk-controlled decisions](docs/risk-adaptation.md) | [Allocation and error targets](docs/risk-adaptation-protocol.md) |
| Can a calibrated gate improve final grades at fixed capacity? | [Five-grade cascade](docs/risk-cascade.md) | [Queue protection and acceptance criteria](docs/risk-cascade-protocol.md) |
| Can a separate severe penalty and uncertainty veto reduce false zeros? | [Asymmetric cascade](docs/asymmetric-cascade.md) | [Loss matrix and Pareto selection](docs/asymmetric-cascade-protocol.md) |
| Do the severe error limits hold for new patients? | [Patient holdout and risk analysis](docs/severe-validation.md) | [Sampling and statistical decision](docs/severe-validation-protocol.md) |
| Can a different queue recover severe cases? | [Rescue heads and expert routing](docs/severe-rescue.md) | [Source selection and active diagnostics](docs/severe-rescue-protocol.md) |
| Does a local specialist recover shared errors? | [High-resolution attention and complementary training](docs/lesion-specialist.md) | [Study protocol](docs/lesion-specialist-protocol.md) |
| Do lesion masks help across sites? | [Regional supervision and artifact adjustment](docs/explicit-lesions.md) | [Study protocol](docs/explicit-lesions-protocol.md) |
| Does lesion consistency transfer to patient scores? | [Counterfactual training and stress tests](docs/counterfactual.md) | [Paired protocol](docs/counterfactual-protocol.md) |
| Does joint training stabilize both inputs? | [Patient decisions and branch sensitivity](docs/joint-fusion.md) | [Joint fusion protocol](docs/joint-fusion-protocol.md) |

## Dataset audit

The [224 × 224 APTOS dataset](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data) contains 3,662 PNGs with five grades from 0 (no DR) through mild, moderate, severe and 4 (proliferative DR).

The [duplicate audit](reports/data_audit/duplicates.csv) found 3,534 distinct decoded RGB images. In the historical split, **31 of 733 test rows had exact matches in training**. A [second review of 139 candidate pairs](reports/data_audit/near_pair_review.csv) identified 12 likely same-photo links. Grouped v2 joins these links and exact copies, leaving the other 127 candidates unlinked by this review.

The [frozen manifest](data/processed/diabetic_retinopathy/image_metadata.csv) retains every record. Only `primary` rows enter training, normalization, calibration and evaluation.

| Primary train | Primary validation | Reserved test | Redundant copies | [Conflicting labels](reports/data_audit/label_conflicts.csv) |
| ---: | ---: | ---: | ---: | ---: |
| 2,229 | 560 | 697 | 97 | 79 rows in 37 groups |

Conflicting grades retain their source labels and stay in review. No retained group crosses partitions. Patient identifiers are unavailable, so patient independence remains unverified. See the [split rules, class counts and audit commands](docs/dataset.md).

## Getting started

### 1. Environment setup

Use Python 3.11 or later. Run commands from the repository root after cloning.

```bash
git clone --branch codex/dr-joint-fusion https://github.com/mjavadzare/medical-ai-platform.git
cd medical-ai-platform
python -m venv venv
```

Activate with `.\venv\Scripts\Activate.ps1` in PowerShell or `source venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements-train.txt
python -m pip install -r requirements-serve.txt onnx
python -m ruff check .
python -m pytest -q
```

To redraw the subgroup figure from the published JSON without downloading images or training models, run `python -m modules.diabetic_retinopathy.evaluation.plot_groupdro`.

### 2. Reproduce the validation study

Download the [Kaggle archive](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data) and place `train.csv` and the five class folders under `data/raw/diabetic_retinopathy/`. Use the committed manifest. Raw images, model weights and the feature cache are excluded from this release.

<details>
<summary>Run the 50 ResNet50 configurations and the frozen encoder benchmark in order</summary>

The first step loads ImageNet weights, downloading them if needed, and caches features under `data/processed/diabetic_retinopathy/mitigation/`. Later comparisons reuse earlier checkpoints. Run these commands in a separate checkout to preserve your existing local outputs.

```bash
python -m modules.diabetic_retinopathy.training.frame_features
python -m modules.diabetic_retinopathy.training.mitigation
python -m modules.diabetic_retinopathy.evaluation.compare_mitigation
python -m modules.diabetic_retinopathy.training.train_grl
python -m modules.diabetic_retinopathy.evaluation.compare_grl
python -m modules.diabetic_retinopathy.training.train_grl --multistep
python -m modules.diabetic_retinopathy.evaluation.compare_multistep
python -m modules.diabetic_retinopathy.training.train_grl --conditional
python -m modules.diabetic_retinopathy.evaluation.compare_conditional
python -m modules.diabetic_retinopathy.training.train_groupdro
python -m modules.diabetic_retinopathy.evaluation.compare_groupdro
python -m modules.diabetic_retinopathy.evaluation.plot_groupdro
python -m modules.diabetic_retinopathy.training.train_ordinal
python -m modules.diabetic_retinopathy.evaluation.compare_ordinal
python -m modules.diabetic_retinopathy.evaluation.plot_ordinal

# Additional frozen encoders and scale controls
python -m pip install -r requirements-foundation.txt
python -m modules.diabetic_retinopathy.training.foundation_features --download
python -m modules.diabetic_retinopathy.training.train_foundation
python -m modules.diabetic_retinopathy.evaluation.time_foundation
python -m modules.diabetic_retinopathy.evaluation.compare_foundation
python -m modules.diabetic_retinopathy.evaluation.plot_foundation
```

</details>

To evaluate those frozen models on IDRiD, follow the [external validation steps](docs/external-validation.md#reproduction), then run the [single-source](docs/domain-generalization.md#reproduce), [multi-source](docs/multisource.md#reproduce), [test-time adaptation](docs/test-time-adaptation.md#reproduce), [selective prediction](docs/selective-prediction.md#design-and-reproduction) and [conformal risk](docs/conformal-risk.md#reproduce) experiments in order.

With these outputs in place, run the [adaptive conformal comparison](docs/adaptive-conformal.md#reproduce), [active learning for calibration](docs/active-calibration.md#reproduce), [semi-supervised study](docs/semi-conformal.md#reproduce) and [weighted conformal comparison](docs/weighted-conformal.md#reproduce) in order.

For the teacher, student and review-policy experiments, follow the [OOD and distillation reproduction steps](docs/ood-distillation.md#reproduce), then [cross-fit the teacher](docs/oof-distillation.md#interpretation-and-reproducibility) and [train the referral policies](docs/severity-defer.md#limits-and-reproduction).

Use the frozen policies for [DeepDRiD evaluation](docs/independent-validation.md#reproduce), then follow the [multi-view training and evaluation steps](docs/multiview.md#limits-and-reproduction).

Use the original multi-view checkpoints and training caches to [test hierarchical consistency](docs/hierarchy.md#reproduce).

Use the same checkpoints and caches to [learn and compare patient referral policies](docs/disagreement.md#reproduce).

Replay the frozen policies and [evaluate transfer to EyePACS and the MFIDDR examples](docs/patient-external.md#reproduce).

Use the same caches to [compare fields and test sensitivity to image changes](docs/domain-failure.md#reproduce).

Then [train the robust graders and compare the frozen referral policies](docs/robust-grading.md#reproduce).
Continue with [encoder-specific training and the Tianjin evaluation](docs/encoder-specific.md#reproduce).
Then [cross-fit the teachers and train the distilled students](docs/domain-kd.md#reproduce).
Continue with [risk-constrained training and paired evaluation](docs/risk-kd.md#reproduce).
Then [fit and evaluate referral policies at four capacities](docs/risk-defer.md#reproduce).
Continue with [worst-group training and the ODIR evaluation](docs/dro-defer.md#reproduce).
Then [measure oracle bounds and shared errors](docs/oracle-defer.md#reproduce).
Continue with [grade-zero errors, threshold transfer and feature probes](docs/grade-zero.md#scope-and-reproduction).
Then [compare local and source probes, measure feature geometry and render UMAP](docs/representation.md#reproduce).
Use the same patient features to [reproduce the adaptation curves and audit decision errors](docs/label-efficient.md#reproduce).
Then [compare fitting and calibration budgets under false-zero limits](docs/risk-adaptation.md#scope-and-reproduction).
[Evaluate complete five-grade cascades at fixed referral capacity](docs/risk-cascade.md#reproduce), then [compare asymmetric selection and uncertainty vetoes](docs/asymmetric-cascade.md#reproduce).
[Check the frozen policies on disjoint EyePACS patients](docs/severe-validation.md#reproduce).
[Fit rescue heads and compare expert queues on development patients](docs/severe-rescue.md#reproduce).
[Build two-resolution region banks and evaluate complementary specialists](docs/lesion-specialist.md#reproduce).
[Train with IDRiD masks and compare artifact adjustment](docs/explicit-lesions.md#reproduce).
[Generate registered acquisition changes and compare lesion preservation](docs/counterfactual.md#reproduce).
[Train bilateral fusion and stress the local and global branches separately and together](docs/joint-fusion.md#reproduce).

### 3. Training

The full Grouped v2 ResNet50 training run is separate from the frozen-feature study. It saves the best checkpoint by validation macro F1 and the last training state for resuming. This release has no full Grouped v2 test benchmark.

```bash
python -u -m modules.diabetic_retinopathy.training.train
```

### 4. Evaluation, Calibration & ONNX Export

**Reserve this step for final evaluation.** The evaluation and calibration commands read the held-out test set. Fit the temperature on validation data only.

```bash
# Bash, after model selection
MODEL=ResNet50_layer3_layer4_ft_bn_frozen_focal_grouped_v2
CHECKPOINT="modules/diabetic_retinopathy/artifacts/checkpoints/$MODEL/${MODEL}_best_model.pth"
python -m modules.diabetic_retinopathy.evaluation.evaluate --model-name "$MODEL"
python -m modules.diabetic_retinopathy.calibrate \
    --csv-path data/processed/diabetic_retinopathy/image_metadata.csv \
    --checkpoint "$CHECKPOINT"
TEMP=$(python -c "import json; print(json.load(open('reports/calibration_grouped_v2/calibration_report.json'))['optimal_temperature'])")
python -m modules.diabetic_retinopathy.export_onnx \
    --checkpoint "$CHECKPOINT" --temperature "$TEMP" \
    --output "modules/diabetic_retinopathy/artifacts/onnx/$MODEL.onnx" \
    --report reports/onnx/grouped_v2.json
```

To inspect predictions from that checkpoint, run this command in the same Bash session.

```bash
python -u -m modules.diabetic_retinopathy.explainability.gradcam_runner \
    --model-name "$MODEL" --method gradcam++ --layer layer4
```

## Local demo

FastAPI exposes `POST /api/v1/dr/predict`, `POST /api/v1/dr/explain` and `GET /api/v1/dr/history`. Streamlit calls the API and SQLite stores prediction history. The API reports `degraded` at `/health` when the model is unavailable.

**Supply a local checkpoint before running predictions.** The default `MODEL_NAME` is the historical `ResNet50_layer3_layer4_ft_bn_frozen_focal`. The expected paths relative to `modules/diabetic_retinopathy/artifacts/` are

- `checkpoints/<MODEL_NAME>/<MODEL_NAME>_best_model.pth` for PyTorch and Grad-CAM++
- `onnx/<MODEL_NAME>.onnx` for optional ONNX Runtime inference

For the grouped model, export `MODEL_NAME="$MODEL"` and `CALIBRATION_TEMPERATURE="$TEMP"` after step 4. Only the historical model defaults to 0.9196. Other models default to 1.0.

```bash
docker compose -f mlops/docker-compose.yml up --build -d
```

Alternatively, start both services locally in separate terminals with the virtual environment active.

```bash
# Terminal 1
uvicorn app.main:app --reload --port 8000

# Terminal 2
python -m pip install -r requirements-ui.txt
streamlit run ui/streamlit_app.py --server.port 8502
```

[API docs](http://127.0.0.1:8000/docs) · [Health check](http://127.0.0.1:8000/health) · [Streamlit dashboard](http://127.0.0.1:8502)

![Streamlit dashboard showing a retinal image and model outputs](docs/assets/dashboard_preview.jpg)

## Historical benchmarks

[Experiment 07](docs/experiment-07.md) achieved **84.17% accuracy and 0.6977 macro F1** on the original 733-row test set. The [dataset audit](#dataset-audit) found train–test overlap. These figures cannot serve as an independent benchmark or a direct comparison with Grouped v2 validation results.

- **Training history** covers [initial baselines](docs/experiment-01.md), [experiment 02](docs/experiment-02.md), ResNet50 ablations [03](docs/experiment-03.md), [04](docs/experiment-04.md) and [05](docs/experiment-05.md), [EfficientNet-B0](docs/experiment-06.md), [sampling](docs/experiment-08.md) and [DenseNet121](docs/experiment-09.md).
- **Calibration** with a validation-fitted temperature of 0.9196 reduced historical test expected calibration error from 0.0477 to 0.0435. See the [report](reports/calibration/calibration_report.json) and [reliability diagram](reports/calibration/reliability_diagram_test.png).
- **CPU inference** averaged 132.69 ms with PyTorch and 33.57 ms with ONNX Runtime in one [batch-size-one benchmark](reports/onnx/onnx_benchmark.json) with 10 warmups and 50 timed runs. The 3.95× speedup depends on the hardware and runtime.

### A high-confidence error

The historical model predicted severe DR with 96.01% confidence for an image labeled proliferative DR. The two Grad-CAM++ overlays show how the attribution changes with the target class. They do not establish the cause of the error.

| Original | Predicted class · Severe | Source label · Proliferative DR |
| :---: | :---: | :---: |
| ![Retinal photograph](docs/assets/sample_034_original.png) | ![Severe DR overlay](docs/assets/sample_034_overlay.png) | ![Proliferative DR overlay](docs/assets/sample_034_true_class_overlay.png) |

For the historical sample set, `python -m modules.diabetic_retinopathy.explainability.analyze_gradcam` builds CSV error summaries and a local HTML report from the Grad-CAM outputs.

## License

The code is available under the [MIT License](LICENSE). The source dataset is distributed separately on Kaggle.
