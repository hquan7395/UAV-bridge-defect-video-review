# Effect of 44 background training images

Each pair uses the same 425 positive training images, the same annotations, and the same 106 test images with 577 boxes. The background runs add 44 verified empty-label images to training. All 575 images in the augmented dataset have distinct SHA-256 hashes.
All runs use COCO-pretrained YOLO11n, whole images at 1280, seed 42, and the epoch-78 last checkpoint on the 80-epoch schedule. The four controls are the existing checkpoints trained on the prior deduplicated split.
With the epoch count fixed, adding 44 images also adds batches per epoch. The test set contains annotated positive UAV images. Background counts describe predictions with less than 10% IoU to every annotation.

## NMS IoU 70%

| Variant | mAP50–95 control → +44 | Change | mAP50 control → +44 | Matched boxes control → +44 | Unmatched control → +44 | Background control → +44 |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 14.43% → 15.57% | +1.15 pp | 30.29% → 31.82% | 203 → 203 | 269 → 295 | 107 → 100 |
| Class weighting only | 15.00% → 13.19% | -1.81 pp | 31.57% → 27.25% | 200 → 208 | 320 → 321 | 135 → 135 |
| Resampling only | 13.47% → 16.74% | +3.27 pp | 27.90% → 33.60% | 189 → 228 | 317 → 322 | 122 → 131 |
| Weighting and resampling | 14.59% → 12.82% | -1.77 pp | 29.89% → 27.78% | 195 → 200 | 315 → 300 | 120 → 122 |

Counts use confidence at least 25% and match IoU at least 50%.

## NMS IoU 60%

| Variant | mAP50–95 control → +44 | Change | mAP50 control → +44 | Matched boxes control → +44 | Unmatched control → +44 | Background control → +44 |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 14.50% → 15.54% | +1.04 pp | 31.37% → 32.32% | 202 → 201 | 233 → 262 | 99 → 96 |
| Class weighting only | 15.16% → 12.96% | -2.20 pp | 32.21% → 27.80% | 199 → 205 | 282 → 293 | 129 → 131 |
| Resampling only | 13.84% → 16.79% | +2.95 pp | 28.99% → 34.29% | 188 → 224 | 275 → 284 | 115 → 126 |
| Weighting and resampling | 14.44% → 12.75% | -1.68 pp | 30.38% → 28.07% | 194 → 199 | 279 → 261 | 115 → 118 |

Counts use confidence at least 25% and match IoU at least 50%.

## Background errors at comparable recall

At 60% NMS, the background run uses the highest confidence that reaches at least the control’s number of matches at 25%. This test-set diagnostic shows how much of the change persists when the match count is held comparable.

| Variant | Matches control → +44 | Background errors control → +44 | Confidence with +44 |
|---|---:|---:|---:|
| Neither | 202 → 203 | 99 → 99 | 24.44% |
| Class weighting only | 199 → 200 | 129 → 120 | 26.73% |
| Resampling only | 188 → 188 | 115 → 71 | 40.82% |
| Weighting and resampling | 194 → 194 | 115 → 108 | 27.66% |

## Class AP50–95 at 70% NMS

| Class | Test boxes | Neither | Weighting only | Resampling only | Both |
|---|---:|---:|---:|---:|---:|
| Crack | 50 | 5.64% → 7.50% | 3.42% → 5.64% | 3.14% → 3.20% | 2.88% → 3.37% |
| ACrack | 8 | 21.11% → 21.87% | 26.75% → 17.01% | 18.16% → 26.36% | 17.36% → 15.92% |
| Efflorescence | 120 | 12.27% → 15.24% | 14.42% → 14.45% | 12.12% → 13.68% | 14.89% → 12.43% |
| WConccor | 12 | 20.37% → 21.38% | 19.29% → 21.00% | 18.23% → 26.95% | 23.56% → 17.44% |
| Spalling | 51 | 18.10% → 19.02% | 19.18% → 13.19% | 16.98% → 18.19% | 17.81% → 18.66% |
| Wetspot | 60 | 15.37% → 18.43% | 14.65% → 15.17% | 14.54% → 14.67% | 12.95% → 14.69% |
| Rust | 264 | 16.87% → 16.38% | 15.97% → 15.84% | 14.92% → 17.16% | 14.95% → 15.40% |
| ExposedRebars | 12 | 5.69% → 4.78% | 6.34% → 3.21% | 9.68% → 13.73% | 12.34% → 4.69% |
