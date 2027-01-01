# Joint counterfactual consistency and reliability-weighted fusion

**Keep constrained referral as the reference and original fusion as the active comparator.** Joint training improved severe-case ranking on EyePACS. Its reduction in misses relative to original fusion was uncertain there. It missed more severe cases on ODIR and made no difference to misses on Tianjin. Only EyePACS passed the prespecified screen against constrained referral.

[Locked protocol](joint-fusion-protocol.md) · [Input checks](../reports/joint_fusion/views.json) · [Source training](../reports/joint_fusion/training.json) · [Patient results](../reports/joint_fusion/comparison.json) · [1,710 aggregate runs](../reports/joint_fusion/runs.csv)

![Severe-case ranking and changes in patient scores under local, global and combined changes](../reports/joint_fusion/comparison.png)

## Patient decisions at 20% referral

We replayed all 41 historical policies and 16 new variants on the original images. The primary policy sends the same 458 of 2,288 EyePACS patients, 100 of 500 Tianjin patients and 297 of 1,485 ODIR patients to DINOv3 as constrained referral. The additional specialist can promote a referred patient only if both graders predict below grade 3. The three screens have 121, 7 and 82 severe patients respectively.

Entries show **severe misses / non-severe overcalls**, in percent, averaged across five seeds. Cutoffs come from source training except where marked as diagnostics. The [previous local consistency policy](counterfactual.md) selected no promotions, so its selected outcomes match constrained referral.

| Policy and cutoff | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Constrained referral | 18.51 / 21.73 | 57.14 / 7.30 | 26.59 / 13.53 |
| [Original fusion](explicit-lesions.md) 0.35 | 16.53 / 22.46 | 57.14 / 7.59 | 22.20 / 15.00 |
| Local consistency 0.35, diagnostic | 16.69 / 22.63 | 57.14 / 7.83 | 22.20 / 15.20 |
| Equal weights 0.50 | 16.86 / 22.33 | 57.14 / 7.42 | 25.12 / 14.41 |
| Learned gate 0.50 | 16.69 / 22.43 | 57.14 / 7.42 | 24.88 / 14.47 |
| Equal weights with consistency 0.45 | 16.03 / 22.75 | 57.14 / 7.59 | 25.12 / 14.31 |
| **Learned gate with consistency 0.45** | **16.36 / 22.81** | **57.14 / 7.42** | **25.12 / 14.23** |
| Joint 0.35, diagnostic | 15.21 / 23.50 | 57.14 / 7.51 | 24.39 / 14.68 |
| Joint 0.50, diagnostic | 16.53 / 22.57 | 57.14 / 7.42 | 25.12 / 14.07 |
| Joint on miss-risk queue 0.50, diagnostic | 14.88 / 24.87 | 57.14 / 8.68 | 21.71 / 16.02 |

We reranked referrals in 2,000 paired patient bootstrap samples stratified by grade. Negative differences favor the joint model. The table gives percentage point changes in severe misses with 95% intervals.

| Screen | Against constrained | Against original fusion |
|---|---:|---:|
| EyePACS | −2.15 [−3.80, −0.83] | −0.17 [−1.82, +1.32] |
| EyePACS strict | −2.54 [−5.08, −0.63] | −0.95 [−3.49, +1.59] |
| Tianjin, both screens | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| ODIR | −1.46 [−3.90, 0.00] | +2.93 [+0.24, +5.85] |
| ODIR strict | −1.64 [−4.60, 0.00] | +3.28 [+0.33, +7.21] |

At the common 0.35 cutoff the miss difference against original fusion included zero on all main screens. The miss-risk queue exceeded the two-point overcall allowance on EyePACS and ODIR. The primary policy kept severe-to-zero rates unchanged against constrained referral. Its mean cost changed from 0.7781 to 0.7747 on EyePACS, 0.7624 to 0.7628 on Tianjin and 0.7902 to 0.7887 on ODIR. A zero interval on Tianjin describes identical observed miss rates under resampling with very few severe patients.

## Ranking and the gate

| Severe AUROC | EyePACS | Tianjin | ODIR |
|---|---:|---:|---:|
| Original fusion | 0.8687 | 0.8112 | 0.8978 |
| Local consistency | 0.8627 | 0.8231 | 0.8949 |
| Equal weights | 0.8763 | 0.7850 | 0.9012 |
| Learned gate | 0.8821 | 0.7954 | 0.9062 |
| Equal weights with consistency | 0.8825 | 0.8020 | 0.9011 |
| Learned gate with consistency | 0.8904 | 0.8113 | 0.9075 |

On EyePACS, joint AUROC exceeded original fusion by 0.0217 [0.0026, 0.0403]. Among patients both graders called low, AUROC went from 0.7365 to 0.7317. Only a subset of those patients reached review. On ODIR the joint model recovered 1.2 shared misses per seed, compared with 3.6 for original fusion. Overall ranking alone poorly describes the value of a specialist at fixed capacity.

## Which input drove the change?

Reuse the same 64 patients per site from the previous stress test. Change both eyes, keeping the other branch fixed in the single-branch interventions. Report mean absolute change in the specialist's severe score. These interventions measure score stability only. The full queue was evaluated on clean inputs. Intervals resample 64 patients with replacement 2,000 times after averaging paired differences across seeds.

| Site | Local only, original → joint | Global only, original → joint | Both, original → joint | Both, paired change [95% interval] |
|---|---:|---:|---:|---:|
| EyePACS | 0.0272 → 0.0130 | 0.0741 → 0.1376 | 0.0877 → 0.1432 | +0.0555 [0.0284, 0.0858] |
| Tianjin | 0.0270 → 0.0160 | 0.1663 → 0.0844 | 0.1957 → 0.0984 | −0.0972 [−0.1161, −0.0781] |
| ODIR | 0.0309 → 0.0089 | 0.0676 → 0.0860 | 0.0828 → 0.0900 | +0.0073 [−0.0142, 0.0317] |

The global branch received mean weights of 69.0%, 67.6% and 70.2% in the three matched clean samples. With both inputs changed these means were 68.2%, 67.6% and 69.3%. The mean absolute difference between the combined signed change and the sum of the two separate signed changes was 0.0073, 0.0059 and 0.0044. The gate shifted little on average even where the global branch dominated drift. Individual changes may cancel in these averages.

## What was trained

The [previous study](counterfactual.md) changed local tile features while keeping global embeddings fixed. Here both branches see matched changes. They use two representations of the same fundus photographs. This is a single imaging modality. Gradients flow through the regional U-Net, the DINOv3 feature adapter, the severity heads and the learned gate. Tile extraction and the pretrained DINOv3 backbone remain frozen.

- Use 200 screened DeepDRiD patients. Each contributes two simulated bilateral examinations from four images. Keep both examinations in the same one of five patient folds. Assign 50 patients each to exposure, color, blur or JPEG changes with seed 42. Transform both eyes and fields at each branch's own input resolution. These patient photos have no lesion masks to verify preservation.
- Start each regional U-Net from its matching IDRiD consistency checkpoint. On 512-pixel inputs, summarize predicted occupancy of four lesion types over usable tiles by mean, maximum and mean of the top five. Combine eyes by mean and maximum. For 224-pixel inputs, average the bilateral DINOv3 features, standardize on clean training rows within each fold and adapt 384 features to 32.
- Mix logits equally or learn a global weight from branch probabilities, disagreement, confidence, usable area and green-channel intensity and variation. During training the gate receives a soft target favoring the lower-loss branch. The same gate can be evaluated without labels.
- Run a 2 × 2 comparison. All arms receive clean and altered severity supervision, auxiliary losses for both branches and ongoing mask supervision from 52 IDRiD training images. The paired arms additionally penalize tile occupancy change, cosine distance between adapted global vectors and squared change in bilateral severe probability. Use 48 AdamW updates per fit with 48 paired rows and 16 mask images per step. Five seeds × four arms × five folds plus full refits give 120 fits.
- Use source out-of-fold scores to select a specialist cutoff under the historical cost, severe-to-zero and overcall constraints. The primary model selected 0.45. Source severe misses fell from 14.22% to 12.19%, overcalls rose from 7.79% to 9.78% and cost fell from 0.5340 to 0.5145. These are selection estimates.

## Held-out lesion maps

On the same 26 held-out IDRiD photographs, evaluate macro average precision (AP) across four lesion classes and mean absolute probability change on positive tiles. The compound change combines a color cast, blur and JPEG compression. Lower drift means less change.

| Training | Clean AP | Compound AP | Positive tile drift |
|---|---:|---:|---:|
| Original mask model | 0.4613 | 0.4145 | 0.1846 |
| Ordinary augmentation | 0.4682 | 0.4411 | 0.0985 |
| Previous local consistency | 0.4713 | 0.4320 | 0.1254 |
| Equal weights | 0.4661 | 0.4313 | 0.1218 |
| Learned gate | 0.4659 | 0.4314 | 0.1214 |
| Equal weights with consistency | 0.4678 | 0.4332 | 0.1182 |
| Learned gate with consistency | 0.4680 | 0.4333 | 0.1188 |

Continuing to train the U-Net preserved most of the previous clean AP. Ordinary augmentation still gave the best compound AP and lowest positive tile drift.

## Interpretation limits

These are repeated retrospective development screens. Strict subsets overlap the main screens. Tianjin contains only seven severe patients, and ODIR severity comes from keyword proxies. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. Simulated acquisition changes cannot establish real-world lesion preservation. Neither reserved APTOS test outcomes nor the separate EyePACS holdouts were used. The deployment path is unchanged.

## Reproduce

Complete the [previous study](counterfactual.md#reproduce) with the original photographs, ordered tile checkpoints, local models and pinned DINOv3 weights available. The input stage verifies clean training pixels and tiles and checks external patient indices and changed tiles against the prior sample. Only aggregate data and a figure are published.

```bash
python -m modules.diabetic_retinopathy.training.joint_views
python -m modules.diabetic_retinopathy.training.train_joint
python -m modules.diabetic_retinopathy.evaluation.compare_joint
python -m modules.diabetic_retinopathy.evaluation.plot_joint
python -m pytest -q tests/test_joint_views.py tests/test_joint_fusion.py tests/test_compare_joint.py tests/test_joint_reports.py
```

The plot and aggregate tests can be run without patient records.
