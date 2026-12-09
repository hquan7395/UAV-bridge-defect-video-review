# Experiment 3b: color-weighted paired-window screening

Run date: 2026-11-10. Executed in the requested WSL Conda environment `rcl`.

## Finding

**These two simple color weights do not materially solve the background-alarm problem.** Holding the original raw-pixel score and patch size 32 fixed, both weights still flag 54 of 62 candidate-negative validation windows. Allowing each weighted family to select its method and patch size on training data reduces this to 52/62. That modest change does not establish a useful defect screen: 83.9% of candidate negatives still trigger, and paired ranking falls from 66.1% to 58.1% for the selected configurations.

Color is a plausible cue for excluding some surroundings, but a gray region can be concrete, sky, pavement, or a painted beam. Rust, stains, and painted bridge surfaces can be colored. This experiment tests two particular fixed heuristics; it does not establish that every color-based approach must fail.

## Controlled comparison

We reuse experiment 3's exact saved crops, split membership, duplicate exclusions, and grayscale score maps: **320 training pairs and 62 validation pairs**, two nonoverlapping 384 x 384 crops per image after longest-side resizing to 1280. Positive crops contain a complete annotated polygon with margin; candidate negatives avoid all buffered annotations. No crop is reselected using color or score.

The methods remain gradient deviation, raw grayscale-pixel difference, and the fixed random projection, at patch sizes 32, 64, and 128, with half-patch stride. We evaluate 27 combinations (nine original configurations times three weighting variants) and two color-only controls. Original experiment outputs are preserved.

For every configuration, the threshold is the lower 10th percentile of its **training positive** scores, and a score at or above it triggers. All weighted anomaly configurations reach 289/320 (90.3%) training recall. Within each weighting family, select the configuration with lowest training candidate-negative alarm rate, then highest paired ranking, then smaller patch, then method name. Thresholds are recalibrated because weights change the score scale. A lower weighted score alone is not evidence of better separation.

The two formulas and constants below were fixed before this run's validation comparison, without a parameter sweep. However, experiment 3's validation results had already been examined and informed this follow-up. This is **exploratory reuse of validation**, not a fresh confirmatory holdout.

## How the weight works

Let `r, g, b` be sRGB channel values divided by 255, and `clip(x)` clamp to [0,1]. These are hand-set affinities, not calibrated material probabilities.

- **Neutral-color affinity:** `a = 1 - clip((max(r,g,b) - min(r,g,b) - 0.08) / 0.22)`. Achromatic pixels have affinity 1; chroma at least 0.30 has affinity 0. This can also penalize rust or colored paint.
- **Green/blue suppression affinity:** `d = max(g - max(r,b), b - max(r,g))`; `a = 1 - clip((d - 0.03) / 0.12)`. Strong green or blue dominance is downweighted. Red/orange/brown is retained, but so are many dry plants and soil colors.
- **Patch weight:** `w = 0.25 + 0.75 * mean(a within the patch)`. Each patch retains at least one quarter of its original response. All averaging is inside its existing crop; annotation masks do not enter scoring.
- **Weighted patch score:** `s_weighted = w * s_original`.
- **Window score:** mean of the largest `ceil(0.05 * number_of_patches)` weighted patch scores. Weighting occurs before selecting the top patches, so it can change which patches dominate.

An integral image computes patch means. Unlike multiplying every score by one global constant (which would be cancelled by threshold recalibration), spatial color weights can change rankings. Using chroma differences without dividing by brightness avoids extreme ratios in dark pixels, but may leave dark vegetation close to neutral. No white-balance adaptation or material segmentation is included.

## Isolating the effect of color: same raw score, same patch 32

| Variant | Positive recall | Candidate-negative alarms | Paired ranking | AUROC |
|---|---:|---:|---:|---:|
| unweighted | 54/62 (87.1%) | 54/62 (87.1%) | 66.1% | 0.623 |
| neutral | 55/62 (88.7%) | 54/62 (87.1%) | 64.5% | 0.610 |
| green_blue | 54/62 (87.1%) | 54/62 (87.1%) | 66.1% | 0.625 |

![Fixed raw32 comparison](figures/fixed_raw32_comparison.png)

The neutral weight adds one detected positive, from 54 to 55, but leaves all background decisions unchanged. Green/blue weighting leaves positive and negative threshold decisions unchanged. Its paired ranking has the same total, although individual pair orderings can change. The neutral-weight paired-ranking change is -1.6 percentage points with a paired bootstrap interval of -6.5 to +3.2 points.

The original 66.1% paired ranking means 41/62 positive windows score above their **own same-image** negative window. It is a ranking statistic without a threshold, not classification accuracy. Ties receive half credit. AUROC compares every positive with every negative across validation, also with half credit for ties.

## Allowing training-only selection of patch size and method

| Variant | Positive recall | Candidate-negative alarms | Paired ranking | AUROC |
|---|---:|---:|---:|---:|
| unweighted: raw p32 | 54/62 (87.1%) | 54/62 (87.1%) | 66.1% | 0.623 |
| neutral: projected p128 | 56/62 (90.3%) | 52/62 (83.9%) | 58.1% | 0.641 |
| green_blue: raw p128 | 54/62 (87.1%) | 52/62 (83.9%) | 58.1% | 0.626 |

Training alarm rates for these selected configurations are 73.4% unweighted, 70.9% neutral, and 71.2% green/blue. The changes above include both color weighting and configuration selection; they do not isolate color alone. For a matched comparison at the selected configuration, unweighted projected p128 gives 55 positives / 54 negatives flagged, versus neutral projected p128 at 56 / 52. Unweighted raw p128 gives 54 / 54, versus green/blue raw p128 at 54 / 52.

Relative to the original raw-p32 baseline, neutral projected p128 removes two negative flags and changes four positive decisions: three recovered positives and one newly missed positive, for a net gain of two. Green/blue raw p128 removes three negative flags but adds one, and exchanges three detected positives for three others. Thus equal aggregate recall does not imply the same defects were retained. Individual changes are in `validation_decisions.csv`.

Paired bootstrap changes against the original baseline (1,000 resamples of validation pairs, fixed thresholds):

| Selected family | Recall change, percentage points | Background-alarm change, percentage points | Paired-ranking change, percentage points |
|---|---:|---:|---:|
| Neutral | +3.2 [-3.2, +9.7] | -3.2 [-8.1, 0.0] | -8.1 [-19.4, +3.2] |
| Green/blue | 0.0 [-8.1, +8.1] | -3.2 [-9.7, +3.2] | -8.1 [-19.4, +3.3] |

These intervals are conditional on the observed data and frozen training choices. They do not include uncertainty from fitting thresholds, selecting configurations, repeated validation use, or unknown bridge/flight dependence. Zero-width intervals for unchanged binary decisions only reflect zero observed changes; they do not prove zero population effect.

## Does color alone separate the windows?

As a control, use the whole crop's mean affinity alone as its score (higher means more neutral, or less green/blue). Apply the same training-positive threshold rule.

| Variant | Positive recall | Candidate-negative alarms | Paired ranking | AUROC |
|---|---:|---:|---:|---:|
| neutral | 55/62 (88.7%) | 50/62 (80.6%) | 58.1% | 0.548 |
| green_blue | 58/62 (93.5%) | 52/62 (83.9%) | 62.1% | 0.552 |

Validation AUROCs of 0.548 and 0.552 are weak; training AUROCs are 0.472 and 0.463. Color alone does not consistently identify annotated-positive crops in this sample. Fewer alarms at a particular threshold do not by themselves show a strong or transferable color signal. The selected neutral weighted model is still the training-favored choice over these color-only controls.

## What the maps show

The original experiment's six score-blind gallery stems are reused, each with positive and negative crops, giving 12 saved comparison figures. Scores share a scale across weighting variants within each figure; weight maps use a fixed 0.25-to-1 scale. They show the patch grid, not a precise defect mask.

- `bd_img_0157` negative contains dry grass. Green/blue weighting barely changes it (weights approximately 0.99-1.00); neutral weighting reduces some responses but leaves a high score. Dry vegetation is not necessarily green.
- `bd_img_0395` positive contains a beam and vegetation below it. Weights reduce vegetation responses, but the highest grayscale anomaly responses remain concentrated near the lower boundary rather than demonstrating localization of the small spots on the beam. Correctly flagging a positive crop does not prove the score responds to its defect.
- `bd_img_0662` negative is mostly neutral, so both weights are near 1. The weighting has little effect on its low original score.

Local example: dry-grass candidate negative (`figures/bd_img_0157_negative.png`).

Local example: beam and vegetation in a positive crop (`figures/bd_img_0395_positive.png`).

At patch 32, the median per-window mean neutral weight is 0.956 for validation positives and 0.913 for negatives. Green/blue means are 0.992 and 0.989. Many crops therefore receive only mild suppression, especially with the color rule intended to preserve rust-like colors.

## Defect coverage and limits

These are crop-level outcomes, not object detection or segmentation scores. Target-class counts in validation are Rust 27, Spalling 15, Efflorescence 9, Crack 6, and Wetspot 5. None target ACrack, WConccor, or ExposedRebars; incidental defects can occur in a crop. At fixed raw p32, Rust recall remains 25/27 for all variants. In training-selected configurations it is 26/27 for neutral and 24/27 for green/blue; this is too small and confounded by patch/method changes to claim class-level safety. Crack recall remains 3/6. Full target-class counts are in `target_class_recall.csv`.

Candidate negatives remain outside annotations, **not verified defect-free**. Existing visual notes flag possible unannotated damage in some crops. We do not relabel or drop them. Surface differences (bridge versus grass/sky/road), unknown related flights, and the requirement that both windows fit the image remain confounds. Color weighting cannot establish whole-image defect absence, and keeping nonzero weights does not guarantee that a threshold retains every colored defect.

This supports retaining color as an exploratory background cue, not adopting these rules as a reliable prefilter. Stronger evidence would require independently verified negatives on comparable bridge surfaces and a fresh held-out evaluation; repeated tuning on these 62 validation pairs would not provide that evidence.

## Runtime and verification

The median measured overhead is **16.7 ms per 384 x 384 crop** for computing both color affinity maps and all six weight grids together. This is a one-pass diagnostic in `rcl`, excluding disk I/O, original anomaly scoring, multiplication/aggregation, and figures. It is not a complete pipeline benchmark or a fair speed comparison with experiment 2's full-image timings. A deployment using one prior and one grid would need a separate end-to-end measurement.

The run checked exact reproduction of all 6,876 original scalar scores (maximum absolute difference 0), the same 382 included pairs, no exact image-hash overlap across splits, aligned patch-map shapes, finite nonnegative weighted scores, and no weighted score exceeding its original. Synthetic gray/green/blue/rust colors behaved as specified; integral-image weights matched direct patch means for all three patch sizes. The notebook executes in `rcl` and recomputes a selectable example and thresholds from saved scores.

## Files and reproduction

- `../../notebooks/03b_color_weighted_screening.ipynb`: executed notebook, results, color-only control, weights, and selectable examples.
- `../../bridge_dataset/color_weighted.py`: reusable weighting, evaluation, and figure functions.
- `config.json`, `checks.json`: constants, selections, baseline manifest fingerprint, and run checks.
- `window_scores.csv`: 22,156 scalar scores (764 crops times 29 configurations).
- `metrics.csv`, `thresholds.csv`: every split/configuration and training-only thresholds.
- `paired_changes.csv`, `validation_decisions.csv`, `target_class_recall.csv`: paired changes and target-class summaries.
- `weight_diagnostics.csv`, `color_timings.csv`, `figures/`: weights, diagnostic overhead, and 13 figures.

From the project directory in WSL:

```sh
conda activate rcl
python -m jupyterlab notebooks/03b_color_weighted_screening.ipynb
# Existing experiment results are preserved; select a fresh output directory.
python -m bridge_dataset.color_weighted --output reports/paired_windows_color_repeat
```

The runner reuses existing baseline crops/maps and refuses an existing output directory. There is no model training, custom training dataset, raw video processing, or source-annotation editing.

## Appendix: every anomaly configuration on validation

| Variant | Positive recall | Candidate-negative alarms | Paired ranking | AUROC |
|---|---:|---:|---:|---:|
| unweighted: gradient p32 | 58/62 (93.5%) | 54/62 (87.1%) | 48.4% | 0.499 |
| unweighted: raw p32 | 54/62 (87.1%) | 54/62 (87.1%) | 66.1% | 0.623 |
| unweighted: projected p32 | 55/62 (88.7%) | 54/62 (87.1%) | 66.1% | 0.622 |
| unweighted: gradient p64 | 58/62 (93.5%) | 54/62 (87.1%) | 51.6% | 0.488 |
| unweighted: raw p64 | 57/62 (91.9%) | 54/62 (87.1%) | 64.5% | 0.633 |
| unweighted: projected p64 | 58/62 (93.5%) | 54/62 (87.1%) | 61.3% | 0.620 |
| unweighted: gradient p128 | 56/62 (90.3%) | 53/62 (85.5%) | 56.5% | 0.488 |
| unweighted: raw p128 | 54/62 (87.1%) | 54/62 (87.1%) | 61.3% | 0.624 |
| unweighted: projected p128 | 55/62 (88.7%) | 54/62 (87.1%) | 58.1% | 0.626 |
| neutral: gradient p32 | 58/62 (93.5%) | 54/62 (87.1%) | 53.2% | 0.508 |
| neutral: raw p32 | 55/62 (88.7%) | 54/62 (87.1%) | 64.5% | 0.610 |
| neutral: projected p32 | 55/62 (88.7%) | 54/62 (87.1%) | 67.7% | 0.611 |
| neutral: gradient p64 | 58/62 (93.5%) | 54/62 (87.1%) | 51.6% | 0.491 |
| neutral: raw p64 | 57/62 (91.9%) | 53/62 (85.5%) | 64.5% | 0.627 |
| neutral: projected p64 | 57/62 (91.9%) | 53/62 (85.5%) | 59.7% | 0.617 |
| neutral: gradient p128 | 56/62 (90.3%) | 53/62 (85.5%) | 53.2% | 0.482 |
| neutral: raw p128 | 55/62 (88.7%) | 53/62 (85.5%) | 59.7% | 0.640 |
| neutral: projected p128 | 56/62 (90.3%) | 52/62 (83.9%) | 58.1% | 0.641 |
| green_blue: gradient p32 | 58/62 (93.5%) | 54/62 (87.1%) | 53.2% | 0.510 |
| green_blue: raw p32 | 54/62 (87.1%) | 54/62 (87.1%) | 66.1% | 0.625 |
| green_blue: projected p32 | 55/62 (88.7%) | 54/62 (87.1%) | 64.5% | 0.625 |
| green_blue: gradient p64 | 58/62 (93.5%) | 54/62 (87.1%) | 53.2% | 0.488 |
| green_blue: raw p64 | 57/62 (91.9%) | 54/62 (87.1%) | 64.5% | 0.636 |
| green_blue: projected p64 | 58/62 (93.5%) | 54/62 (87.1%) | 61.3% | 0.628 |
| green_blue: gradient p128 | 56/62 (90.3%) | 53/62 (85.5%) | 53.2% | 0.480 |
| green_blue: raw p128 | 54/62 (87.1%) | 52/62 (83.9%) | 58.1% | 0.626 |
| green_blue: projected p128 | 55/62 (88.7%) | 53/62 (85.5%) | 61.3% | 0.633 |
