# Out-of-fold uncertainty transfer protocol

Freeze this comparison before generating any held-out teacher predictions. The earlier [distillation experiments](ood-distillation.md) motivated the question. These cohorts are reused.

## Primary comparison

Does replacing only the teacher uncertainty target improve the student's grade error among the lowest-scoring floor(0.8 × n) images on screened Messidor-2? Compare the five-seed mean paired change against the original auxiliary head. Lower error is better. Rank by the auxiliary score with stable input order at ties. This is a retrospective fixed workload with no target labels used for selection. Use 2,000 paired image bootstrap samples (seed 42), recomputing the budget ranking per method and averaging over matched seeds within each replicate. Report the percentile interval as descriptive, conditional on the fitted models and observed mix. Patient IDs are unavailable.

## Training

- Use the prior 2,229 APTOS Grouped v2 primary rows and 405 cleaned IDRiD training rows in their existing order. Keep APTOS groups intact. For IDRiD group connected components of perceptual hash distances ≤4, including indirect connections. The earlier audit found zero cross-source candidates. These are conservative grouping constraints, not verified identities.
- Use five shuffled StratifiedGroupKFold splits (seed 42) with source × grade strata. Check all ten cells on every training side. Fit five independent DINOv3 CLS linear GroupDRO heads per fold on its complement using the original seeds 10 through 50 in steps of 10 and 30 epochs. Assemble logits in original row order. Every training row must be held out once. Only the supervised teacher heads are cross-fitted. Encoders remain frozen.
- Keep the original student initialization, batches, hard grades, normalization, feature alignment, temperature 2 and loss weights. Cross two choices of probability targets (full or held-out, including ordinal targets) with two choices of auxiliary targets (full or held-out, one minus maximum mean probability at temperature 1). Reuse the full/full control. Add held-out soft distillation without auxiliary or structural losses. This adds 20 student fits. No training on external targets or the reserved APTOS test set.

## Secondary checks

Replay all previous grading and matched referral rows and the full-data teacher. Also compare with ordinary soft distillation, report both external cohorts and APTOS, and evaluate grade confidence on the same auxiliary models. Include macro F1, QWK, Brier score, error AURC, teacher agreement, accepted errors and severe undercalls (accepted grade 3–4 predicted below 3). Keep the original separate APTOS calibration half for transferred 80% thresholds. These thresholds need not yield equal workloads externally. No model selection, deployment changes or clinical claims.
