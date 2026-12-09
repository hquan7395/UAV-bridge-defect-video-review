# Exploratory local-anomaly comparison

Executed in Conda `rcl`, CPU only, on an AMD Ryzen 9 9900X under WSL. NumPy/BLAS and OpenMP thread limits were set to one. Six validation images were selected with seed 42 and reused across all methods and configurations: bd_img_0142, bd_img_0033, bd_img_0353, bd_img_0285, bd_img_0272, bd_img_0167. No models, training, YOLO, or videos were used.

## Patch sizes

Retained 16, 32, 64 pixels at longest side 640, and 32, 64, 128 pixels at longest side 1280. Training-only statistics contain 2,826 polygon instances: at 640, box short-side p25/median/p75 are 13.94/24.90/49.00 px, while long-side median/p90 are 77.27/326.51 px. Polygon area median is 1,069.60 px². The three sizes bracket useful local scales without trying to enclose long defects. Corresponding sizes approximately preserve scene coverage across resolutions. Neither box short side nor polygon area measures physical crack thickness. The choices are exploratory, not optimized on validation annotations.

All five size measures have per-instance CSVs, per-class percentiles, and per-class distribution plots. Integer resizing uses the nominal aspect-preserving scale and records actual x/y scale factors, which can differ slightly because of rounding.

## Visual observations

- In bd_img_0033, the bright opening and beam boundaries dominate the maps. Annotated rust and efflorescence on the beam are not uniformly prominent; small spalling is weak. These signals measure contrast with local surroundings, not defect semantics.
- In bd_img_0272, the sky/concrete boundary gives a strong raw/projected response, while vegetation and utility structure edges also appear. Annotation overlap there cannot distinguish an actual defect response from a structural boundary response.
- In the bd_img_0167 small-defect crop, the narrow annotated spalling/crack region receives a response, but the nearby joint and textured ground compete strongly. Larger patches broaden and merge responses; smaller patches retain localized detail and also more texture responses.
- Joints, structural edges, shadows, background texture, and illumination transitions are common false responses. A broad defect filling most neighboring patches can disappear into its own local background. Nearby overlapping patches also share pixels, despite excluding the query patch itself.

Raw and projected maps have Pearson correlations **0.975–0.997** (median **0.993**) across 36 image/configuration pairs. Relative L2 score error is **6.2–10.3%** (median **8.8%**). The projection preserves much of the raw pattern, including its false responses; this is not evidence of defect-detection accuracy.

## Measured overhead

Median total milliseconds per image, over six images × three repetitions for each method/configuration:

| Longest side | Patch | Gradient | Raw pixels | Projected pixels | Projected / raw |
|---:|---:|---:|---:|---:|---:|
| 640 | 16 | 111.2 | 128.9 | 112.0 | 0.869 |
| 640 | 32 | 109.5 | 124.6 | 106.5 | 0.855 |
| 640 | 64 | 111.1 | 122.0 | 108.8 | 0.892 |
| 1280 | 32 | 125.5 | 228.0 | 135.3 | 0.593 |
| 1280 | 64 | 128.3 | 216.6 | 132.5 | 0.612 |
| 1280 | 128 | 123.9 | 209.4 | 133.1 | 0.636 |

Projection reduced total time by approximately **11–15% at 640** and **36–41% at 1280** in this implementation. Shared resize/grayscale/gradient preprocessing from the large original RGB images dominates many totals (roughly 105–129 ms). Small differences between gradient and projected total times at 640 should not be treated as a reliable ranking: preprocessing and timing variation dominate their score-computation difference.

Raw scoring uses vectorized float64 integral sums across full pixel descriptors; projection uses a float32 matrix multiplication followed by the same background aggregation in 64 dimensions. Its savings here come largely from reducing aggregation memory/work. This comparison does not establish a speedup over every possible optimized raw implementation.

One-time matrix creation took 13.4/0.77/2.11/8.27 ms for patch sizes 16/32/64/128; the first includes RNG initialization overhead. Matrices are saved and reused. Timings include preprocessing, patch extraction, projection when applicable, and scoring; exclude disk loading, matrix construction, plotting, and report writing. Shared preprocessing is separately recorded but included in every method's total. The full table also records milliseconds per resized megapixel, descriptor dimensions, patch-count ranges, and relative times. Repetition-level data are retained for checking variation. No GPU synchronization is needed because all computation is on the CPU.

## Basic checks and limitations

Scores are finite and nonnegative; grids match across methods; explicit corner/center reference neighborhoods confirm query exclusion; projected scoring agrees with projecting the raw difference; seeded matrices reproduce exactly. Polygon overlays and map/crop alignment were visually inspected. Source files were only read.

Display limits are pooled 99th percentiles across this fixed exploratory sample, fixed across frames/configurations, and shared by raw/projected distances. Colors may clip, but saved NPZ scores are unchanged. These display limits are not evaluation thresholds. Gray margins have no patch centers and are not artificial image padding. Dataset split leakage from exact duplicates remains as documented in stage 1. No defect-detection accuracy, precision, recall, or generalization claim is made.
