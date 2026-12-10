# UAV bridge-defect project

This project evaluates ways to screen UAV bridge imagery, trains eight-class YOLO11n box detectors, and provides a local video inspector for reviewing detections. The pipeline converts polygon annotations to boxes, removes exact duplicate images, and creates a held-out test split that balances class counts and defect sizes.

Cheap image scores flagged too many backgrounds to be useful for screening at the desired recall. Across four seeds, the **Simple** detector averaged **14.27% mAP50–95**, and the **Full recipe** with background images, class weighting, and resampling averaged **13.60%** at 70% NMS IoU. The comparison documents missed annotations, localization errors, and the precision–recall tradeoff at different confidence thresholds. [Final paper](reports/paper/bridge_defect_paper_final.pdf) · [Four-seed results](reports/training/uav_dedup_background_ablation/repeat_seeds/comparison.md)

## Setup

Run the commands from the repository root in Bash. The study used the `rcl` Conda environment in WSL. Install a CUDA-enabled PyTorch build for your GPU before the training requirements.

```bash
# Create the environment if needed
conda create -n rcl python=3.14
conda activate rcl
python -m pip install -r requirements.txt
# For detector training, evaluation, or video inference
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
```

Supply these local inputs for reproduction. The code and numerical reports are included in the repository.

- `data/01_curated_dataset_images_annotations/` with the 663 original UAV images and polygon labels.
- `data/bridge_yolo_detect_balanced_bg/` with the study's prepared split, 44 reviewed training backgrounds, and `background_manifest.csv`. Preserve the original files and manifests for the matched ablation.
- `yolo11n.pt` at the repository root to initialize training from the same checkpoint. The pilot also requires a local video.

## Reproduce the main results

### Prepare the datasets

Run the three export commands when the corresponding prepared folders are absent. The last command verifies the supplied background split against the deduplicated control and writes the training configurations.

```bash
python -m bridge_dataset prepare
python -m bridge_dataset prepare-detect
python -m bridge_dataset.deduplicated_detection prepare
python -m bridge_dataset.background_detection check
```

### Screening

The paired-window command writes to a fresh output directory. Whole-image and threshold runs refresh the matching reports in the working tree.

```bash
python -m bridge_dataset.paired_windows --output tmp/paired_windows
python -m bridge_dataset.whole_image_screening
python -m bridge_dataset.screening_thresholds
```

### Four-seed detector comparison

The final study uses 1280 px training and evaluation and the epoch-78 `last.pt` checkpoint. The first loop creates the seed-42 control runs reused in the background ablation. Seed 45 exports per-image predictions for the diagnostics.

```bash
(
  set -e
  variants=(unweighted weighted resampled weighted_resampled)
  for variant in "${variants[@]}"; do
    python -m bridge_dataset.deduplicated_detection run "$variant"
  done
  for seed in 42 43 44 45; do
    options=(--seed "$seed")
    if [[ "$seed" == 45 ]]; then
      options+=(--save-json)
    fi
    for arm in control backgrounds; do
      for variant in "${variants[@]}"; do
        python -m bridge_dataset.background_detection run "$arm" "$variant" "${options[@]}"
      done
    done
  done
  python -m bridge_dataset.background_seed_analysis
)
```

### Confidence thresholds and video pilot

Recompute calibration from the included seed-45 predictions and the local test set. After training, run the two seed-45 baselines on a local video and open the video and its detections JSON in `tools/video_inspector/inspector.html`.

```bash
python reports/training/uav_dedup_background_ablation/repeat_seeds/calibration/thresholds.py \
  --output tmp/threshold_analysis.json
python tools/video_inspector/precompute_video.py /path/to/inspection.mp4
```

[Video inspector instructions](tools/video_inspector/README.md)

## License

The project software is licensed under [GNU Affero General Public License v3.0 only](LICENSE) (`AGPL-3.0-only`). See the [manuscript rights notice](reports/paper/RIGHTS.md) for the final paper and its LaTeX source bundle.
