# Background training images across four seeds

The experiment pairs the same checkpoint recipe with and without 44 background training images for each seed. All runs use the same deduplicated split, 1280-pixel training and inference, and the epoch-78 last checkpoint.
Seed confidence intervals use paired Student t intervals across seeds 42, 43, 44, and 45. A negative background count change means fewer predictions at confidence at least 50% with IoU below 10% against every annotation.

## NMS IoU 70%

| Variant | Mean mAP50–95 control → +44 | AP change in pp with 95% CI | Mean confident background boxes control → +44 | Background change with 95% CI |
|---|---:|---:|---:|---:|
| Neither | 14.27% → 14.54% | +0.27 [-1.37, +1.91] | 42.50 → 47.00 | +4.50 [-7.58, +16.58] |
| Class weighting only | 13.99% → 14.62% | +0.63 [-2.76, +4.02] | 46.00 → 44.00 | -2.00 [-22.17, +18.17] |
| Resampling only | 14.45% → 15.29% | +0.84 [-2.43, +4.11] | 52.25 → 47.00 | -5.25 [-16.30, +5.80] |
| Weighting and resampling | 14.40% → 13.60% | -0.80 [-1.83, +0.24] | 55.00 → 45.75 | -9.25 [-21.18, +2.68] |

The background AP effect with weighting minus the effect without weighting is -0.64 [-4.22, +2.94] percentage points, averaged over the two resampling settings.

| Variant | Seed 42 AP change in pp | Seed 43 AP change in pp | Seed 44 AP change in pp | Seed 45 AP change in pp |
|---|---:|---:|---:|---:|
| Neither | +1.15 | +0.96 | +0.08 | -1.11 |
| Class weighting only | -1.81 | +0.49 | +3.39 | +0.45 |
| Resampling only | +3.27 | -1.74 | +1.17 | +0.66 |
| Weighting and resampling | -1.77 | -0.40 | -0.59 | -0.44 |

## NMS IoU 60%

| Variant | Mean mAP50–95 control → +44 | AP change in pp with 95% CI | Mean confident background boxes control → +44 | Background change with 95% CI |
|---|---:|---:|---:|---:|
| Neither | 14.26% → 14.58% | +0.32 [-1.22, +1.86] | 41.75 → 45.75 | +4.00 [-7.33, +15.33] |
| Class weighting only | 14.11% → 14.62% | +0.51 [-3.06, +4.07] | 45.25 → 43.50 | -1.75 [-23.66, +20.16] |
| Resampling only | 14.67% → 15.32% | +0.65 [-2.74, +4.03] | 50.25 → 46.50 | -3.75 [-12.69, +5.19] |
| Weighting and resampling | 14.49% → 13.67% | -0.83 [-1.75, +0.09] | 55.00 → 45.25 | -9.75 [-21.89, +2.39] |

The background AP effect with weighting minus the effect without weighting is -0.64 [-4.14, +2.86] percentage points, averaged over the two resampling settings.

| Variant | Seed 42 AP change in pp | Seed 43 AP change in pp | Seed 44 AP change in pp | Seed 45 AP change in pp |
|---|---:|---:|---:|---:|
| Neither | +1.04 | +0.98 | +0.30 | -1.04 |
| Class weighting only | -2.20 | +0.51 | +3.29 | +0.44 |
| Resampling only | +2.95 | -2.15 | +1.29 | +0.50 |
| Weighting and resampling | -1.68 | -0.50 | -0.65 | -0.47 |

## Final-seed prediction bootstrap

Paired percentile intervals resample the same 106 images together in both arms 10,000 times. These intervals describe the test-image sample for seed 45.

| NMS IoU | Variant | Confident background boxes control → +44 | Count change with 95% CI |
|---:|---|---:|---:|
| 70% | Neither | 46 → 55 | +9 [-7, +26] |
| 70% | Class weighting only | 49 → 37 | -12 [-30, +4] |
| 70% | Resampling only | 47 → 49 | +2 [-11, +15] |
| 70% | Weighting and resampling | 64 → 47 | -17 [-35, +0] |
| 60% | Neither | 43 → 53 | +10 [-4, +25] |
| 60% | Class weighting only | 49 → 37 | -12 [-30, +4] |
| 60% | Resampling only | 47 → 48 | +1 [-12, +14] |
| 60% | Weighting and resampling | 64 → 47 | -17 [-35, +0] |

The background label is relative to the annotations. The intervals cover seed variation or image variation as indicated.

## Seed 45 prediction exports and diagnostics

| Variant | Training backgrounds | Prediction JSON at 70% NMS | Prediction JSON at 60% NMS | Diagnostics at 60% NMS |
|---|---|---|---|---|
| Neither | 0 | [JSON](seed_45/control/unweighted/test_nms_0.70/predictions.json) | [JSON](seed_45/control/unweighted/test_nms_0.60/predictions.json) | [TIDE](seed_45/control/unweighted/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/control/unweighted/prediction_diagnostics_nms_0.60/loose.txt) |
| Neither | 44 | [JSON](seed_45/backgrounds/unweighted/test_nms_0.70/predictions.json) | [JSON](seed_45/backgrounds/unweighted/test_nms_0.60/predictions.json) | [TIDE](seed_45/backgrounds/unweighted/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/backgrounds/unweighted/prediction_diagnostics_nms_0.60/loose.txt) |
| Class weighting only | 0 | [JSON](seed_45/control/weighted/test_nms_0.70/predictions.json) | [JSON](seed_45/control/weighted/test_nms_0.60/predictions.json) | [TIDE](seed_45/control/weighted/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/control/weighted/prediction_diagnostics_nms_0.60/loose.txt) |
| Class weighting only | 44 | [JSON](seed_45/backgrounds/weighted/test_nms_0.70/predictions.json) | [JSON](seed_45/backgrounds/weighted/test_nms_0.60/predictions.json) | [TIDE](seed_45/backgrounds/weighted/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/backgrounds/weighted/prediction_diagnostics_nms_0.60/loose.txt) |
| Resampling only | 0 | [JSON](seed_45/control/resampled/test_nms_0.70/predictions.json) | [JSON](seed_45/control/resampled/test_nms_0.60/predictions.json) | [TIDE](seed_45/control/resampled/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/control/resampled/prediction_diagnostics_nms_0.60/loose.txt) |
| Resampling only | 44 | [JSON](seed_45/backgrounds/resampled/test_nms_0.70/predictions.json) | [JSON](seed_45/backgrounds/resampled/test_nms_0.60/predictions.json) | [TIDE](seed_45/backgrounds/resampled/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/backgrounds/resampled/prediction_diagnostics_nms_0.60/loose.txt) |
| Weighting and resampling | 0 | [JSON](seed_45/control/weighted_resampled/test_nms_0.70/predictions.json) | [JSON](seed_45/control/weighted_resampled/test_nms_0.60/predictions.json) | [TIDE](seed_45/control/weighted_resampled/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/control/weighted_resampled/prediction_diagnostics_nms_0.60/loose.txt) |
| Weighting and resampling | 44 | [JSON](seed_45/backgrounds/weighted_resampled/test_nms_0.70/predictions.json) | [JSON](seed_45/backgrounds/weighted_resampled/test_nms_0.60/predictions.json) | [TIDE](seed_45/backgrounds/weighted_resampled/prediction_diagnostics_nms_0.60/tide.txt), [Loose](seed_45/backgrounds/weighted_resampled/prediction_diagnostics_nms_0.60/loose.txt) |
