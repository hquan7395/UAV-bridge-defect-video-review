# YOLO11n inference resolution comparison

Both runs used the same checkpoint and the same 133 test images with 709 annotated boxes.
Original-resolution inference processed each full frame individually. 50 frames needed bottom or right padding to the next multiple of 32 pixels. The 960 run used the benchmark batch size of 32.
The reported model forward times exclude image decoding, input preparation, and postprocessing.
Ultralytics precision, recall, and F1 average across classes at the confidence selected by each run’s smoothed macro F1 curve.

## Overall metrics

| Metric | 960 pixels | Original resolution | Change |
|---|---:|---:|---:|
| mAP50 | 37.74% | 12.29% | -25.45 pp |
| mAP75 | 16.96% | 4.19% | -12.77 pp |
| mAP50–95 | 18.54% | 5.53% | -13.01 pp |
| Precision | 41.09% | 27.98% | -13.11 pp |
| Recall | 45.94% | 19.65% | -26.29 pp |
| F1 | 42.85% | 19.85% | -22.99 pp |
| Confidence at peak smoothed macro F1 | 13.81% | 28.43% | +14.61 pp |
| Model forward time per image (ms) | 1.92 | 99.21 | +97.29 ms |

## Per-class scores

Each cell shows 960 pixels → original resolution.

| Class | Test boxes | AP50 | AP75 | AP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Crack | 64 | 22.88% → 8.35% | 5.29% → 0.37% | 7.58% → 2.36% | 30.90% → 16.96% | 31.25% → 23.44% | 31.07% → 19.68% |
| ACrack | 12 | 58.47% → 16.30% | 31.17% → 0.47% | 32.17% → 4.60% | 59.75% → 26.50% | 75.00% → 25.00% | 66.51% → 25.73% |
| Efflorescence | 150 | 35.96% → 9.93% | 15.83% → 5.45% | 17.02% → 5.46% | 34.76% → 15.52% | 44.00% → 15.33% | 38.84% → 15.42% |
| WConccor | 15 | 47.75% → 26.29% | 37.44% → 21.11% | 29.64% → 15.81% | 53.69% → 30.02% | 60.00% → 33.33% | 56.67% → 31.59% |
| Spalling | 62 | 32.09% → 6.98% | 12.83% → 3.52% | 14.28% → 3.75% | 28.90% → 16.76% | 37.37% → 12.90% | 32.59% → 14.58% |
| Wetspot | 73 | 44.55% → 4.80% | 14.81% → 0.39% | 21.73% → 2.17% | 44.69% → 8.63% | 50.68% → 6.85% | 47.50% → 7.64% |
| Rust | 318 | 37.76% → 10.77% | 10.87% → 1.84% | 15.67% → 4.06% | 33.06% → 17.01% | 43.96% → 27.04% | 37.74% → 20.89% |
| ExposedRebars | 15 | 22.50% → 14.89% | 7.48% → 0.38% | 10.24% → 6.03% | 42.99% → 92.44% | 25.27% → 13.33% | 31.83% → 23.31% |

## Fixed confidence comparison

A detection counts as a match at confidence ≥25% with the right class and IoU ≥0.50.
Overall precision, recall, and F1 here use totals across detections.

| Metric | 960 pixels | Original resolution |
|---|---:|---:|
| Matched boxes | 270 | 159 |
| Unmatched predictions | 318 | 887 |
| Missed annotations | 439 | 550 |
| Precision | 45.92% | 15.20% |
| Recall | 38.08% | 22.43% |
| F1 | 41.63% | 18.12% |

| Class | Matches | Unmatched predictions | Misses | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Crack | 16 → 18 | 19 → 87 | 48 → 46 | 45.71% → 17.14% | 25.00% → 28.12% | 32.32% → 21.30% |
| ACrack | 5 → 4 | 4 → 14 | 7 → 8 | 55.56% → 22.22% | 41.67% → 33.33% | 47.62% → 26.67% |
| Efflorescence | 59 → 25 | 66 → 158 | 91 → 125 | 47.20% → 13.66% | 39.33% → 16.67% | 42.91% → 15.02% |
| WConccor | 9 → 5 | 7 → 15 | 6 → 10 | 56.25% → 25.00% | 60.00% → 33.33% | 58.06% → 28.57% |
| Spalling | 19 → 8 | 25 → 52 | 43 → 54 | 43.18% → 13.33% | 30.65% → 12.90% | 35.85% → 13.11% |
| Wetspot | 34 → 5 | 27 → 69 | 39 → 68 | 55.74% → 6.76% | 46.58% → 6.85% | 50.75% → 6.80% |
| Rust | 127 → 92 | 167 → 492 | 191 → 226 | 43.20% → 15.75% | 39.94% → 28.93% | 41.50% → 20.40% |
| ExposedRebars | 1 → 2 | 3 → 0 | 14 → 13 | 25.00% → 100.00% | 6.67% → 13.33% | 10.53% → 23.53% |

## Four displayed examples

The 960-pixel gallery was corrected to use the one-based class IDs in the exported prediction file. The full-test metrics above use the validator’s internal class IDs.

- bd_img_0269 matched 8 of 17 annotations at 960 and 5 at original resolution.
- bd_img_0103 matched 3 of 4 annotations at 960 and 0 at original resolution.
- bd_img_0382 matched 5 of 9 annotations at 960 and 1 at original resolution.
- bd_img_0402 matched 5 of 11 annotations at 960 and 8 at original resolution.

## 1280-pixel whole-image inference

Both resized runs used batch 32 and the same checkpoint and test images. The box AP metrics use the same matching and candidate settings. Precision, recall, and F1 in the first table are class averages at each run’s selected confidence.

| Metric | 960 pixels | 1280 pixels | Change |
|---|---:|---:|---:|
| mAP50 | 37.74% | 40.02% | +2.28 pp |
| mAP75 | 16.96% | 17.06% | +0.10 pp |
| mAP50–95 | 18.54% | 18.92% | +0.38 pp |
| Precision | 41.09% | 47.65% | +6.55 pp |
| Recall | 45.94% | 43.21% | -2.73 pp |
| F1 | 42.85% | 44.38% | +1.54 pp |
| Confidence selected for F1 | 13.81% | 26.23% | +12.41 pp |
| Model forward time per image | 1.92 ms | 2.80 ms | +0.88 ms |

### At 25% confidence and box IoU ≥ 0.50

| Metric | 960 pixels | 1280 pixels | Change |
|---|---:|---:|---:|
| Matched boxes | 270 | 284 | +14 |
| Unmatched predictions | 318 | 373 | +55 |
| Missed annotations | 439 | 425 | -14 |
| Precision | 45.92% | 43.23% | -2.69 pp |
| Recall | 38.08% | 40.06% | +1.97 pp |
| F1 | 41.63% | 41.58% | -0.05 pp |

### Per-class scores

Cells show 960 pixels → 1280 pixels.

| Class | Test boxes | AP50 | AP75 | AP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Crack | 64 | 22.88% → 28.11% | 5.29% → 4.89% | 7.58% → 9.45% | 30.90% → 39.87% | 31.25% → 32.81% | 31.07% → 36.00% |
| ACrack | 12 | 58.47% → 63.72% | 31.17% → 44.79% | 32.17% → 36.51% | 59.75% → 65.43% | 75.00% → 66.67% | 66.51% → 66.04% |
| Efflorescence | 150 | 35.96% → 34.46% | 15.83% → 15.77% | 17.02% → 16.17% | 34.76% → 45.52% | 44.00% → 39.33% | 38.84% → 42.20% |
| WConccor | 15 | 47.75% → 48.48% | 37.44% → 23.23% | 29.64% → 26.18% | 53.69% → 35.87% | 60.00% → 60.00% | 56.67% → 44.90% |
| Spalling | 62 | 32.09% → 30.54% | 12.83% → 9.27% | 14.28% → 13.79% | 28.90% → 38.90% | 37.37% → 28.76% | 32.59% → 33.07% |
| Wetspot | 73 | 44.55% → 45.15% | 14.81% → 20.47% | 21.73% → 22.58% | 44.69% → 54.95% | 50.68% → 45.21% | 47.50% → 49.60% |
| Rust | 318 | 37.76% → 33.82% | 10.87% → 10.33% | 15.67% → 15.10% | 33.06% → 41.99% | 43.96% → 39.60% | 37.74% → 40.76% |
| ExposedRebars | 15 | 22.50% → 35.88% | 7.48% → 7.77% | 10.24% → 11.61% | 42.99% → 58.64% | 25.27% → 33.33% | 31.83% → 42.51% |
