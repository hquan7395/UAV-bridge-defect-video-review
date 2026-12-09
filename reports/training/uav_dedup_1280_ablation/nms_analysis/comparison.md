# NMS IoU on the deduplicated UAV dataset

I scored the weighting-only final checkpoint at 1280 on all 106 test images and 577 annotations.
All runs used class-aware NMS and the same candidate confidence floor of 0.001.

## Same-class annotation overlap

| Split | Images | Boxes | Same-class pairs | Pairs above 0.70 | Images with a pair above 0.70 |
|---|---:|---:|---:|---:|---:|
| train | 425 | 2297 | 3662 | 0 | 0 |
| test | 106 | 577 | 875 | 0 | 0 |

## Threshold sweep

Matches, unmatched predictions, misses, and F1 use confidence ≥0.25 and matching IoU ≥0.50.

| NMS IoU | mAP50 | mAP75 | mAP50–95 | Matches | Unmatched | Misses | F1 at 25% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 31.76% | 11.66% | 14.64% | 190 | 241 | 387 | 37.70% |
| 0.40 | 31.93% | 11.68% | 14.74% | 193 | 256 | 384 | 37.62% |
| 0.50 | 32.14% | 11.89% | 14.94% | 196 | 267 | 381 | 37.69% |
| 0.60 | 32.21% | 12.15% | 15.16% | 199 | 282 | 378 | 37.62% |
| 0.70 | 31.57% | 12.10% | 15.00% | 200 | 320 | 377 | 36.46% |
| 0.80 | 29.92% | 12.31% | 14.74% | 203 | 397 | 374 | 34.49% |
| 0.90 | 25.37% | 12.36% | 13.27% | 205 | 692 | 372 | 27.82% |

This post-hoc sweep measures sensitivity on the existing test set.
