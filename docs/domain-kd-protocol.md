# Domain-robust knowledge distillation protocol

Freeze the design before fitting. Both EyePACS and Tianjin informed the hypothesis in the [previous experiment](encoder-specific.md). This is an exploratory replay. Only the 200 screened DeepDRiD training patients contribute to fitting and normalization. Keep both encoders frozen, the 697 reserved APTOS test outcomes unused and the serving model unchanged.

## Question

Does matching DINOv3 across simulated acquisition changes lower standalone Atto patient cost versus the frame-heavy Atto control? Use the full method as the candidate, assess each main cohort separately and require improvement on both for a general improvement claim. Report intervals and the number of seeds improving. Cost counts one per wrong patient grade and four extra for a missed grade 3–4. Report grade-zero recall, exact error, misses, overcalls, teacher agreement, uncertainty gap, teacher-correct grade-zero retention and multiclass Brier score alongside cost. A low uncertainty gap alone need not imply better calibration.

## Training

- For each of five matched seeds, train five filter-heavy DINOv3 heads following the previous stratified patient folds. Fit normalization on the training fold only. Predict both eyes and the patient on clean, resolution, geometry and interpolation inputs held out as a unit. Only frozen backbone embeddings are shared across folds.
- Retain the previous supervised clean and frame-heavy paired objective, architecture, seeds, batches and optimizer. For soft distillation add teacher-to-student KL scaled by temperature squared at T=2, equally weighting eye and patient tasks. Compare clean teacher targets with averaging teacher probabilities across all four inputs. Apply each target to both student inputs.
- Compare three additions to the four-input target separately and together. Match centered cosine similarities between patients using mean DINOv3 embeddings across inputs and Atto hidden features (weight 1). Match cumulative grade probabilities at T=1 with threshold weights 2, 1, 2, 1 for boundaries after grades 0–3 (weighted mean squared loss, multiplier 2). Match uncertainty (one minus maximum probability) to the pooled teacher at T=1 (squared loss, multiplier 1). Include a label-only ordinal control using those same thresholds and hard targets on top of the original supervised loss.
- Train all seven variants for 30 epochs. No early stopping or target selection. Replay the supervised baseline exactly. Only Atto is required at student inference.

## Comparison

Reuse the [previous screens and budgets](encoder-specific-protocol.md). Check historical results for original, geometry, interpolation, mixture with consistency and encoder-specific training. Report standalone, frozen patient-only and direct referral, DINOv3 alone and the expectation under uniform fixed-budget referral. Keep the previous full-data filter-heavy teacher on referral for all new arms and the encoder-specific control. Earlier controls retain their own teachers. No refitting routers. Evaluate clean single-field pairs only. Avoid laterality-specific metrics.

Use 2,000 paired patient bootstrap draws stratified on observed grades, averaging seed differences and reranking the queue within each draw. Report the primary contrast for standalone and the secondary patient-only comparison. Repeat on overlapping strict screens. Interpret severe results with caution, especially the seven severe patients in Tianjin and one in its strict subset. These intervals condition on the fitted models. No multiple-comparison adjustment. Publish aggregate metrics only.
