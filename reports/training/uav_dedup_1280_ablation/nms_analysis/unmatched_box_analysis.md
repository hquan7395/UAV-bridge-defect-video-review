# Unmatched predictions across the NMS sweep

All rows use the weighting-only last checkpoint at 1280 on the same 106 test images. Predictions have confidence at least 25%. Ultralytics matched each prediction to at most one annotation of the same class at IoU at least 50%.

The categories follow the project’s earlier error breakdown in the order shown below.

- **Duplicate** overlaps a same-class annotation by at least 50%, with that annotation already claimed by a higher-ranked prediction.
- **Poor fit** overlaps a same-class annotation by at least 10%, with same-class IoU below 50%.
- **Wrong class** overlaps another class by at least 10%, with same-class IoU below 10%. This includes boxes with both a class and localization error.
- **Background** has IoU below 10% with every annotation. The label describes annotation overlap.

| NMS IoU | Duplicate | Poor fit | Wrong class | Background | Total unmatched | Matched |
|---:|---:|---:|---:|---:|---:|---:|
| 30% | 1 | 91 | 29 | 120 | 241 | 190 |
| 40% | 5 | 98 | 32 | 121 | 256 | 193 |
| 50% | 8 | 103 | 33 | 123 | 267 | 196 |
| 60% | 14 | 105 | 34 | 129 | 282 | 199 |
| 70% | 33 | 111 | 41 | 135 | 320 | 200 |
| 80% | 70 | 129 | 46 | 152 | 397 | 203 |
| 90% | 233 | 182 | 65 | 212 | 692 | 205 |

## Change from 70% to 60% NMS

| Outcome | At 70% | At 60% | Net change |
|---|---:|---:|---:|
| Duplicate | 33 | 14 | -19 |
| Poor fit | 111 | 105 | -6 |
| Wrong class | 41 | 34 | -7 |
| Background | 135 | 129 | -6 |

## Error count by predicted class at 60% NMS

| Predicted class | Duplicate | Poor fit | Wrong class | Background |
|---|---:|---:|---:|---:|
| Crack | 0 | 6 | 3 | 11 |
| ACrack | 0 | 0 | 1 | 1 |
| Efflorescence | 3 | 22 | 11 | 40 |
| WConccor | 2 | 1 | 3 | 2 |
| Spalling | 1 | 10 | 2 | 7 |
| Wetspot | 2 | 16 | 3 | 9 |
| Rust | 6 | 50 | 11 | 59 |
| ExposedRebars | 0 | 0 | 0 | 0 |
