# UAV instance segmentation experiments

The highest observed mask mAP50–95 was **12.45%** with COCO, 80 cap at 960 evaluated on whole images at 960.

All runs used YOLO11n-seg in the rcl Conda environment with Ultralytics 8.4.209 and seed 42. The dataset uses the original UAV instance polygons in the same split as the box experiments. Training used 574 images with 3,034 polygons. Validation used 89 images with 507 polygons across eight classes. Exact image copies were grouped within splits.

## Shared whole-image evaluation at 960

| Training configuration | Epochs run | Selected epoch | Mask mAP50 | Mask mAP50–95 | Box mAP50 | Box mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| COCO, 40 cap at 960 | 40 | 40 | 26.31% | 10.29% | 30.64% | 14.53% |
| Pooled Roboflow features, 40 cap at 960 | 40 | 37 | 18.16% | 8.38% | 24.40% | 12.97% |
| Four-class Roboflow features, 40 cap at 960 | 40 | 38 | 21.62% | 8.68% | 26.17% | 14.13% |
| COCO, 80 cap at 960 | 74 | 54 | 26.13% | 12.45% | 30.76% | 16.57% |
| COCO, 80 cap at 1280 | 73 | 53 | 26.94% | 10.80% | 34.31% | 15.49% |
| COCO, 80 cap at 1280, class-weighted | 68 | 48 | 28.66% | 12.36% | 35.44% | 16.29% |
| COCO, 7 cap with native 1280 crops | 7 | 7 | 0.76% | 0.32% | 0.88% | 0.27% |

## Additional inference settings

| Training configuration | Inference | Mask mAP50 | Mask mAP50–95 | Box mAP50 | Box mAP50–95 |
|---|---|---:|---:|---:|---:|
| COCO, 80 cap at 960 | whole images at 1280 | 19.74% | 7.66% | 25.91% | 11.76% |
| COCO, 80 cap at 1280 | whole images at 1280 | 29.30% | 11.48% | 34.65% | 15.21% |
| COCO, 80 cap at 1280 | native 1280 crops | 5.93% | 2.43% | 6.06% | 2.68% |
| COCO, 80 cap at 1280, class-weighted | whole images at 1280 | 23.74% | 9.33% | 30.20% | 12.98% |
| COCO, 7 cap with native 1280 crops | native 1280 crops | 1.52% | 0.43% | 1.62% | 0.57% |

## Effect of class weighting on mask AP50–95

Both models trained at 1280. The columns compare whole-image inference at 960 and 1280.

| Class | Validation polygons | Unweighted, 960 | Weighted, 960 | Unweighted, 1280 | Weighted, 1280 |
|---|---:|---:|---:|---:|---:|
| Crack | 46 | 2.01% | 1.76% | 3.97% | 2.08% |
| ACrack | 5 | 0.14% | 17.03% | 7.30% | 16.65% |
| Efflorescence | 101 | 12.43% | 11.55% | 10.66% | 10.58% |
| WConccor | 7 | 34.13% | 35.02% | 26.39% | 13.71% |
| Spalling | 40 | 0.81% | 1.47% | 3.16% | 0.85% |
| Wetspot | 50 | 21.97% | 17.00% | 23.73% | 17.12% |
| Rust | 245 | 14.55% | 14.99% | 16.34% | 13.56% |
| ExposedRebars | 13 | 0.37% | 0.03% | 0.25% | 0.08% |

## Experimental details

- Both Roboflow models supplied the YOLO11n backbone and neck weights. All three 40-epoch runs started with the same COCO segmentation head. Ultralytics adapted the classifier to the eight UAV classes during setup.
- All training used batch 8. Early-stopping patience was 12 for the 40-epoch configurations, 20 for the 80-epoch configurations, and 4 for native tiling. Ultralytics selected checkpoints by the sum of box and mask mAP50–95. Training validation allowed 50 retained detections, and final evaluation used a 300-detection cap, confidence 0.001, and NMS IoU 0.7.
- The weighted run used cls_pw=0.5, which applies a normalized inverse square-root frequency weight to the classification loss.
- Native training used 6,366 crops with nominal 20% overlap and original pixel scale. 3,339 crops had no labeled polygon after the crop filter. Seven epochs allow 5,572 training batches, compared with 5,760 for 80 whole-image epochs at batch 8. Native evaluation merges crop predictions for each original validation image.
- This comparison uses one seed and one validation split. The split groups exact copies. Independence by bridge or flight remains unverified.

The [metrics and checkpoint manifest](uav_segmentation_comparison.json) contains every evaluation, per-class mask and box metrics, and checkpoint paths and hashes.
