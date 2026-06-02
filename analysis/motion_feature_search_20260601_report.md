# Japan All Motion Feature Search

## Evaluation protocol

- Dataset: `dataset/jp_all_20260522` (38 videos).
- Split: the existing subject-level 5-fold split.
- Training trajectory: GT annotations from each training fold.
- Held-out trajectory: detector bounding boxes and nnU-Net masks from the existing inference outputs.
- No held-out GT trajectory is used to construct classification features.
- Tabular screen: 380 compact, interpretable 1D-3D combinations with RF screening, followed by 500-tree RF and XGBoost validation for the top candidates.
- Time-series screen: 39 compact timeline combinations evaluated with MultiRocket. The strongest candidates were repeated 10 times because the official numba implementation has small kernel-sampling variance.
- PatchTST was also tested as a cross-check, but it was unstable on this small dataset.

## Interpretable feature definitions

Let the calibrated centroid at frame `t` be `p_t`, and let:

`d_t = ||p_t - p_(t-1)||`

`L_t = sum(i=1..t) d_i`

`L = L_T`

The strongest time-series candidates are:

| Feature | Formula | Interpretation |
|---|---|---|
| Cumulative displacement ratio | `r_t = L_t / L` | Fraction of the total projected path completed by frame `t`; captures motion rhythm. |
| Instantaneous path efficiency | `e_t = ||p_t - p_0|| / L_t` | Straight-line distance from the starting point divided by the travelled path so far; lower values indicate detours or reversals. |
| Frame displacement | `d_t` | Calibrated centroid movement between adjacent frames. |
| Distance-from-start ratio | `||p_t - p_0|| / max_t ||p_t - p_0||` | Normalized excursion from the initial position. |

All ratios are dimensionless. They remain easy to interpret despite the fact that ultrasound records a 2D projection of movement occurring in 3D space.

For the tabular classifier, the strongest compact feature was:

| Feature | Formula | Interpretation |
|---|---|---|
| Motion efficiency | `||p_T - p_0|| / L` | Net displacement divided by total path length. Values near 1 indicate a straighter projected path. |

## Tabular results

The best validated RF candidate is a single feature. Adding more summary features does not improve it consistently.

| Classifier | Features | Acc | Sens | Spec | AUC |
|---|---|---:|---:|---:|---:|
| RF | Motion efficiency | **71.1%** | **72.7%** | **68.8%** | **0.746** |
| RF | Motion efficiency + maximum distance from start | 68.4% | 77.3% | 56.2% | 0.740 |
| RF | P90 displacement + maximum distance from start + mean turn angle | 63.2% | 59.1% | 68.8% | 0.737 |
| RF | Motion efficiency + timing at 25%, 50%, and 75% of path | 65.8% | 77.3% | 50.0% | 0.714 |

The original TabX motion subset contains a PCA-derived feature. For a paper-facing simplified motion descriptor, the single motion-efficiency feature is easier to justify and performed better in this motion-only experiment.

## Time-series results

### Full screen

The best simple timeline is the cumulative displacement ratio alone. Adding CSA deformation channels did not help.

| MultiRocket timeline | Acc | Sens | Spec | AUC |
|---|---:|---:|---:|---:|
| Cumulative displacement ratio only | 76.3% | 59.1% | 100.0% | **0.892** |
| Existing vX motion: displacement + cumulative ratio | 60.5% | 40.9% | 87.5% | 0.776 |
| Existing vX + path + speed | 65.8% | 45.5% | 93.8% | 0.790 |
| Existing vX + CSA adjacent-frame deformation | 65.8% | 59.1% | 75.0% | 0.707 |

### Repeated MultiRocket validation

| Timeline | Runs | Mean Acc | Mean Sens | Mean Spec | Mean AUC | AUC range |
|---|---:|---:|---:|---:|---:|---:|
| Cumulative displacement ratio only | 10 | 75.0% | 57.3% | 99.4% | **0.907** | 0.889-0.920 |
| Cumulative ratio + instantaneous path efficiency | 10 | **83.2%** | **80.0%** | **87.5%** | 0.871 | 0.864-0.881 |
| Instantaneous path efficiency only | 10 | 76.1% | 74.1% | 78.8% | 0.825 | 0.812-0.838 |
| Cumulative ratio + distance-from-start ratio | 10 | 68.9% | 72.3% | 64.4% | 0.812 | 0.798-0.824 |

There are two reasonable paper-facing choices:

1. Use cumulative displacement ratio alone when prioritizing ranking performance and a minimal one-channel representation.
2. Use cumulative displacement ratio plus instantaneous path efficiency when prioritizing balanced default-threshold classification.

## CSA deformation

Adjacent-frame CSA deformation was tested as:

`log(CSA_t / CSA_(t-1))`

The pixel-to-area calibration factor cancels within this ratio, so it is dimensionless. It did not improve held-out classification. The likely cause is frame-level segmentation-mask jitter. CSA can remain as a geometry channel, but adjacent-frame CSA deformation should not be added as a motion feature based on this experiment.

## PatchTST note

PatchTST did not reproduce the MultiRocket improvements. For example, cumulative displacement ratio alone reached AUC `0.369` with PatchTST. With only 38 videos, MultiRocket is the more appropriate time-series classifier for these compact motion timelines.

## Interpretation and next step

These results are exploratory feature-selection results on the Japan All cohort. The best candidate should be frozen before reporting a final performance estimate. A strict paper-ready estimate should be produced with nested cross-validation or a separate held-out cohort.

Recommended frozen TSC motion representation:

`[cumulative_displacement_ratio_t, instantaneous_path_efficiency_t]`

This removes the less useful raw displacement channel from the motion-only representation and remains straightforward to describe in Materials and Methods.
