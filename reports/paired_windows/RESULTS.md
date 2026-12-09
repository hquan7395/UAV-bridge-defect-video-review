# Experiment 3: paired-window screening

The cheap pixel signals show **modest ranking separation, but no useful screening at the training-selected operating point** in this experiment. Background labels are also imperfect: several candidate-negative crops visibly need annotation review. These results are conditional on the existing annotations, not validated defect/no-defect ground truth.

## Setup

Executed in Conda `rcl` under WSL on the existing CPU environment. Considered all 663 annotated images, preserving the original split and source files. Each image was resized with aspect ratio preserved to a longest side of 1280 pixels. Two equal, nonoverlapping 384×384 windows were selected using a deterministic 16px grid and seed 42. Positive windows fully contain at least one annotated polygon with a 16px inset. Candidate negatives avoid all polygons expanded by a square 16px buffer. Selection uses annotation geometry, never the anomaly score. Actual dimensions, x/y scale factors, window coordinates, target annotation line, and exclusions are saved.

Each window is scored independently using the previous gradient-deviation, raw-pixel, and 64-dimensional Gaussian-projected signals at patch sizes 32, 64, and 128. Stride is half the patch size; local neighborhoods have radius two grid steps and exclude the query. Grayscale/gradients/neighborhoods are computed inside each crop. Full-image RGB resizing precedes crop extraction, so interpolation has a small footprint across a crop edge; its footprint is smaller than the annotation buffer. There is no model, training, YOLO inference, or video processing.

The fixed window aggregate is the mean of the largest ceil(5% × patch count) patch scores. This uses 27, 7, and 2 patches respectively at patch sizes 32, 64, and 128; the larger-patch aggregate is therefore especially coarse. For every configuration, the lower training-positive 10th percentile is the threshold, with `score >= threshold` considered positive. This targets at least 90% training recall. Configuration selection minimizes training candidate-negative false alarms; ties use training paired ranking, then patch/method order. Validation was not used for selection.

## Pair availability and duplicate handling

| Original split | Included distinct pairs | Ineligible images | Cross-split duplicates excluded | Within-split duplicates excluded |
|---|---:|---:|---:|---:|
| Train | 320 | 152 | 0 | 58 |
| Validation | 62 | 38 | 30 | 3 |

473 images had feasible pair geometry. Of the 190 ineligible images, 105 had no buffered negative window and 85 had no fully contained defect with the required margin. Coordinates for all 473 feasible pairs remain in the manifest. Crops and scores are saved for the 382 distinct included pairs, totaling 764 crops and 6,876 scalar method/patch scores.

The original assignment is unchanged. Metrics retain the first eligible representative of each exact image hash within a split, and exclude every validation image hash that appears anywhere in the original training split. All included train/validation hashes are disjoint. This removes known exact duplication, but cannot establish independence by bridge, flight, or physical defect.

Validation target annotations comprise 27 Rust, 15 Spalling, 9 Efflorescence, 6 Crack, and 5 Wetspot instances. Other classes might occur incidentally within positive crops, but there are no selected target examples of ACrack, WConccor, or ExposedRebars. This is not a per-class performance study. Feasibility rules favor sufficiently small, containable defects and images with annotation-free space.

## Training-selected result

**Raw-pixel difference, patch 32**, threshold **0.09646366**, was chosen using training data. Training recall was 90.3% and candidate-negative false alarms were 73.4%.

On 62 retained validation pairs:

- Positive-window recall: **54/62 = 87.1%** (paired bootstrap interval 79.0–95.2%).
- Candidate-negative false-alarm rate: **54/62 = 87.1%** (77.4–95.2%).
- Positive score exceeds its paired negative: **41/62 = 66.1%** (54.8–77.4%).
- Cross-window AUROC: **0.623**.

At this threshold, the signal rejects eight candidate negatives while missing eight positives. Its balanced accuracy is 50% on these candidate labels. The ranking result suggests some local association, but the overlap is too large for useful high-recall filtering here. Intervals resample parent-image pairs 1,000 times with seed 42, holding the training threshold fixed. They do not cover annotation uncertainty, configuration-selection uncertainty, or unknown group dependence.

## All prespecified validation comparisons

Every threshold below was selected from training positives. The table is descriptive; the best validation row was not used to choose the deployed candidate configuration.

| Patch | Signal | Recall | Candidate-negative alarms | Paired ranking | AUROC |
|---:|---|---:|---:|---:|---:|
| 32 | Gradient | 93.5% | 87.1% | 48.4% | 0.499 |
| 32 | Raw | 87.1% | 87.1% | 66.1% | 0.623 |
| 32 | Projected | 88.7% | 87.1% | 66.1% | 0.622 |
| 64 | Gradient | 93.5% | 87.1% | 51.6% | 0.488 |
| 64 | Raw | 91.9% | 87.1% | 64.5% | 0.633 |
| 64 | Projected | 93.5% | 87.1% | 61.3% | 0.620 |
| 128 | Gradient | 90.3% | 85.5% | 56.5% | 0.488 |
| 128 | Raw | 87.1% | 87.1% | 61.3% | 0.624 |
| 128 | Projected | 88.7% | 87.1% | 58.1% | 0.626 |

Projection preserves much of raw-pixel behavior, including its background responses; it does not solve screening specificity. Gradient scores show approximately chance-level cross-window ranking in this sample. Runtime is not re-benchmarked here; experiment 2 supplies the computation comparison.

## Visual review and label limitations

All 62 retained validation candidate negatives were inspected on six contact sheets. This was a thumbnail-level review, not expert defect verification. No samples were removed or thresholds retuned after viewing their results.

- Several backgrounds contain possible unannotated defect-like features: rusty-looking streaks in bd_img_0033, crack-like pavement features in bd_img_0225, coating-loss-like patches under the deck in bd_img_0235, spots on the beam in bd_img_0395, rusty/coating-loss-like areas in bd_img_0592 and bd_img_0612, and dense surface accumulations in bd_img_0647. These should not be asserted defect-free. Specific notes are saved in `negative_review_notes.csv`.
- Many candidate negatives contain vegetation, soil, rocks, sky, water, railings, joints, or strong shadow boundaries. Their texture and geometry naturally trigger local anomaly scores. Pairing within the same image does not ensure the same material or illumination within the two crops.
- A few crops are dark, blurred, or nearly featureless. Fine missed defects cannot be ruled out from these views. A 16px exclusion buffer controls proximity to known polygons, not annotation completeness.

Consequently, the measured alarm rate is a **candidate-negative alarm rate**, not a reliable false-positive rate against verified defect-free surfaces. Contaminated negatives could reduce apparent separation, while surface/context differences could bias it in either direction. This experiment provides weak evidence of ranking information but no evidence yet of a useful whole-image screening threshold. A next controlled study should first verify background labels and compare like bridge surfaces, retaining difficult normal joints and shadows; thresholds should then be recalibrated on reviewed training crops before independent validation.

## Artifacts and verification

- Executed notebook: `notebooks/03_paired_window_screening.ipynb`.
- Reusable runner/functions: `bridge_dataset/paired_windows.py`.
- Manifests, score/threshold/metric CSVs, configuration, saved crops and per-patch maps, paired galleries, validation charts, and all candidate-negative review sheets: `reports/paired_windows/`.
- Checks: deterministic selection; impossible-pair handling; positive containment; buffered-negative exclusion; equal-sized disjoint windows; finite nonnegative scores; top-5% aggregation; simple known-result metric checks; disjoint included image hashes; and notebook execution without errors. No extensive new test infrastructure was added.

Reproduce in `rcl` with `python -m bridge_dataset.paired_windows --output reports/paired_windows_repeat`. Existing experiment outputs are never overwritten by the runner. Source images, labels, raw videos, original split, and earlier experiment outputs remain unchanged.
