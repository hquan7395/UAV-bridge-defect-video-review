# Duplicate-free UAV box detector experiment

Removed 132 exact file duplicates before splitting. The resulting split has 425 training images and 106 test images.
Duplicate groups retain the image with the most annotated boxes, with image ID breaking ties. 0 removed copies had different box labels.

All runs started from COCO-pretrained YOLO11n, trained on whole images at 1280 and evaluated at 1280. Each evaluation used last.pt at the fixed 78-epoch cutoff on the 80-epoch schedule. The test set was excluded from training and checkpoint selection.
Weights are based on the inverse square root of the original training box counts, normalized to mean one. Resampled runs repeat training images to increase rare-class box exposure. Extra samples increase training batches per epoch.

## Held-out test results

| Training variant | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 30.29% | 10.60% | 14.43% | 36.62% | 32.65% | 33.66% |
| Class weighting only | 31.57% | 12.10% | 15.00% | 50.55% | 33.51% | 37.42% |
| Resampling only | 27.90% | 10.66% | 13.47% | 39.96% | 32.18% | 34.16% |
| Weighting and resampling | 29.89% | 12.47% | 14.59% | 50.46% | 28.37% | 35.21% |

Precision, recall, and F1 are macro averages at Ultralytics’ confidence selected by smoothed F1.

## Class distribution and AP50–95

| Class | Unique-data boxes | Test target | Test boxes | Train boxes | Boxes per resampled epoch | Neither | Weighting | Resampling | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crack | 250 | 50 | 50 | 200 | 212 | 5.64% | 3.42% | 3.14% | 2.88% |
| ACrack | 38 | 8 | 8 | 30 | 45 | 21.11% | 26.75% | 18.16% | 17.36% |
| Efflorescence | 597 | 119 | 120 | 477 | 487 | 12.27% | 14.42% | 12.12% | 14.89% |
| WConccor | 61 | 12 | 12 | 49 | 73 | 20.37% | 19.29% | 18.23% | 23.56% |
| Spalling | 252 | 50 | 51 | 201 | 218 | 18.10% | 19.18% | 16.98% | 17.81% |
| Wetspot | 300 | 60 | 60 | 240 | 253 | 15.37% | 14.65% | 14.54% | 12.95% |
| Rust | 1319 | 264 | 264 | 1055 | 1137 | 16.87% | 15.97% | 14.92% | 14.95% |
| ExposedRebars | 57 | 11 | 12 | 45 | 67 | 5.69% | 6.34% | 9.68% | 12.34% |

All comparisons use a single seed and the same exact-duplicate-free split.
