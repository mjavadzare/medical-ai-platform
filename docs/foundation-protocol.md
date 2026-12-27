# Frozen encoder benchmark protocol

This plan precedes fitting the new heads. The [50 previous results](ordinal-severity.md) are known. This study is exploratory and reuses the 560 Grouped v2 validation images. Keep the 697 test images reserved and serving unchanged.

## Encoders and views

Keep the original 224 × 224 field, ImageNet normalization, frozen weights and ordered primary rows. Reuse the [existing views](mitigation-protocol.md) without center crops. Compare the existing ResNet50 ImageNet V2 with three public timm checkpoints. Use full precision and one forward pass per image and view. The two transformer readouts share that pass.

| Backbone | Readout | Width |
| --- | --- | ---: |
| ResNet50 | Global mean | 2048 |
| [ConvNeXt V2 Atto](https://huggingface.co/timm/convnextv2_atto.fcmae_ft_in1k) | Pooled pre-classifier features | 320 |
| [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) | CLS and, separately, mean patch tokens | 384 each |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | CLS and, separately, mean patch tokens | 384 each |

Exclude all prefix tokens when pooling patches, including four storage tokens in DINOv3. Use the timm 224 input configuration for both ViTs. Pin revisions and verify file hashes before loading. This compares available frozen representations. Architecture, pretraining, feature dimension and scale can all differ. The retinal RETFound checkpoint requires approved access and is outside this run. Unknown overlap with pretraining corpora limits independence claims.

## Matched training

Compare six identical recipes per readout, using raw encoder outputs to match the published heads. Use original CE, width weighting, background augmentation, mixed augmentation with consistency and CE, and that same mixed recipe with either the cost-sensitive or squared CDF objective. Use the existing [linear](mitigation-protocol.md) and [ordinal](ordinal-protocol.md) implementations. Reuse the corresponding six ResNet50 controls. Each arm has five seeds (10, 20, 30, 40, 50), 30 epochs, batch size 64, AdamW at 0.003 and cosine decay. No encoder fitting or threshold tuning on the test set.

For a separate scale check, repeat the mixed CE comparison for all six representations after subtracting the original training mean vector and dividing by a single training root mean squared centered feature norm, then multiplying by 10. Apply those same statistics to every view. Keep these six controls out of model selection.

## Comparison

The primary question is whether changing the representation improves five-grade macro F1 under mixed CE with consistency. Also evaluate grade MAE, grade ≥3 average precision (AP3), quadratic kappa, both AUROCs, calibration, worst exact-grade recall, cross-fitted severity decisions and mean probability drift at grades ≥2 and ≥3. Reuse the [severity evaluation](ordinal-protocol.md) and 1,000 matched grade-by-width stratified resamples for paired 95% intervals on F1, MAE, AP3 and both drifts. Compare raw arms with matched ResNet50 recipes and the previous reference. Compare scaled arms with scaled ResNet50. Report all previous methods on the same endpoints.

For a research replacement require higher macro F1, no higher MAE, no lower AP3 and neither drift higher than the previous mixed CE reference. Also require grade ≥2 AUROC within 0.01 or better and worst-group recall at least as high as that reference. Rank qualifying raw models by macro F1 then AP3. Otherwise retain the previous reference. These are descriptive point-estimate rules. Intervals omit refitting, model selection, repeated validation, multiplicity and unknown patient clustering. No deployment decision.
