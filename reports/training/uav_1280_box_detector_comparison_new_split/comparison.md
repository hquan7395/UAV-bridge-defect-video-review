# Box detectors trained at 1280 on the new split

All four saved checkpoints were evaluated on the same 133 images and 709 boxes. Each used whole-image inference at 1280, batch 32, FP16, confidence floor 0.001, NMS IoU 0.70, and a maximum of 300 detections per image.
Exact image hashes show that 113 of the 133 images appeared in each older model’s training set. All 133 were held out from the current model’s training.

## Full split

| Model | Test images in training | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 | Forward ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier whole-image, unweighted | 113 | 81.19% | 65.86% | 59.72% | 85.65% | 76.27% | 78.10% | 3.21 |
| Earlier whole-image, weighted only | 113 | 80.73% | 59.40% | 56.02% | 87.36% | 70.25% | 76.87% | 2.05 |
| Earlier trained on native crops | 113 | 6.48% | 0.11% | 1.66% | 23.39% | 10.10% | 9.91% | 2.41 |
| Current weighted and resampled | 0 | 40.02% | 17.06% | 18.92% | 47.65% | 43.21% | 44.38% | 2.37 |

Precision, recall, and F1 above use the confidence selected for each model’s smoothed macro F1.

### Fixed 25% confidence and IoU ≥ 0.50

| Model | Matches | Unmatched predictions | Misses | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier whole-image, unweighted | 605 | 206 | 104 | 74.60% | 85.33% | 79.61% |
| Earlier whole-image, weighted only | 552 | 175 | 157 | 75.93% | 77.86% | 76.88% |
| Earlier trained on native crops | 35 | 136 | 674 | 20.47% | 4.94% | 7.95% |
| Current weighted and resampled | 284 | 373 | 425 | 43.23% | 40.06% | 41.58% |

### Full-split AP50–95 by class

| Class | Test boxes | Earlier unweighted | Earlier weighted | Earlier crop-trained | Current |
|---|---:|---:|---:|---:|---:|
| Crack | 64 | 55.52% | 44.06% | 1.26% | 9.45% |
| ACrack | 12 | 78.33% | 81.42% | 0.19% | 36.51% |
| Efflorescence | 150 | 66.13% | 59.43% | 1.91% | 16.17% |
| WConccor | 15 | 60.06% | 64.07% | 7.76% | 26.18% |
| Spalling | 62 | 59.30% | 54.23% | 0.50% | 13.79% |
| Wetspot | 73 | 71.93% | 64.29% | 0.06% | 22.58% |
| Rust | 318 | 64.12% | 56.72% | 1.63% | 15.10% |
| ExposedRebars | 15 | 22.33% | 23.94% | 0.00% | 11.61% |

## Images outside all four training sets

The intersection contains 20 images and 104 boxes. The older runs used their validation split for checkpoint selection, and these images came from that validation pool. Some classes have few annotations. AP averages across the classes present in this subset.

| Model | mAP50 | mAP75 | mAP50–95 |
|---|---:|---:|---:|
| Earlier whole-image, unweighted | 25.01% | 9.85% | 11.68% |
| Earlier whole-image, weighted only | 31.55% | 17.38% | 16.26% |
| Earlier trained on native crops | 2.50% | 0.10% | 0.77% |
| Current weighted and resampled | 23.19% | 8.30% | 10.20% |

Subset support per class is Crack 7, ACrack 2, Efflorescence 24, WConccor 2, Spalling 12, Wetspot 11, Rust 43, ExposedRebars 3.
