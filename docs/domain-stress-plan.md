# Exploratory stress test after the site probes

The site probes in the failure analysis separated the cohorts by outline alone, and grade-zero contrast was lower on EyePACS. To check whether the frozen patient systems react to these properties, run one additional diagnostic on DeepDRiD. This plan uses observed image summaries and is separate from the original protocol.

Use all 100 validation patients. Repeat both single-field runs and average after reranking. Test these fixed variants on the existing 224-pixel RGB inputs.

- Unchanged control. Reproduce the cached features and previous single-field outcomes.
- Resize each frame to 188 pixels square with area interpolation and center it on black. This approximates the lower quartile of EyePACS grade-zero frame area given the DeepDRiD median area. It also changes resolution.
- Resize to 188 then back to 224 with linear interpolation. This is a partial control for loss of resolution.
- Scale channel deviations from each channel's own mean inside the red-threshold-25 filled contour by 0.75, leaving the exterior unchanged. This approximates the ratio of median grayscale contrast between sources.
- Apply the contrast change then the centered resize.

Measure grade-zero recall, error, weighted cost, misses and overcalls under all prior policies. Report sensitivity descriptively, without tuning. These synthetic perturbations cannot isolate which acquisition or labeling differences drive the external gap. They are not proposed preprocessing for use on patients.
