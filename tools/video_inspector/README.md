# Video inspector (pilot)

Two pieces:

1. `precompute_video.py` runs both baselines (seed-45 Simple and Full recipe; the Full recipe model is stored under the key "Complex" in the detections file) on one video, once, and writes `<video>.detections.json`.
2. `inspector.html` is a local browser tool. Open it in Chrome or Edge (double-click), then open the video and its detections file. Nothing is uploaded; everything runs in the browser.

## 1. Precompute

```sh
conda activate rcl
# From the project root with training dependencies installed
# quick check on the first 20 seconds
python tools/video_inspector/precompute_video.py data/03_curated_dataset_bridge_videos/bd_vid_0001.mp4 --max-seconds 20
# full video
python tools/video_inspector/precompute_video.py data/03_curated_dataset_bridge_videos/bd_vid_0001.mp4
```

Defaults: every 3rd frame (about 10 fps), `imgsz 1280`, confidence floor 0.10, NMS IoU 0.70, batch 8, GPU 0.
Output: `reports/video_inspector/<video>.detections.json`. The script prints decode time and model time separately — that is the compute measurement for the pilot.
The defaults use the two local seed-45 checkpoints under `reports/training/uav_dedup_background_ablation/repeat_seeds/seed_45/`.

- Simple: `control/unweighted/weights/last.pt`
- Full recipe: `backgrounds/weighted_resampled/weights/last.pt`

Use `--simple` and `--complex` to supply alternate checkpoint paths, `--complex none` for Simple only, or `--stride 1` to keep every frame.

## 2. Inspect

Open `inspector.html`, then **Open video…** and **Open detections…**.

- **Preset:** Strict = calibrated per-class thresholds (high precision); Thorough = one global threshold (0.30 Simple, 0.25 Full recipe); moving any slider switches to Custom.
- **Model:** Simple, Full recipe, or Both must agree (a box is kept only if the other model has a same-class box overlapping it by IoU ≥ 0.3; its confidence is the lower of the two).
- Crack and ExposedRebars are listed separately under **Needs review** (low reliability).
- **Minimum time on screen:** a finding must be detected in at least this many used frames (default 3). **Join gaps up to:** how long a finding can disappear and still count as the same one.
- **Efficiency lab:** simulate cheaper runs — every Nth frame, only when the view changes, keyframes only, and dropping the blurriest frames. The readout shows frames used and how many confirmed defects are still found.
- **Click a box on the video** to select that finding in the list (the video pauses). With **All raw detections** on, clicking a box that is not a finding explains why it was filtered out (threshold, too few frames, or hidden class).
- **Review keys:** ↑/↓ move, Y confirm, N reject, U unsure, Space play/pause, B boxes on/off. Verdicts are stored per video in the browser and survive setting changes; use **Save verdicts / Load verdicts** to keep them as files.
- **Export findings CSV:** current findings with times, boxes, verdicts and the settings used.

Expected-precision hints next to each slider come from the still-image test set (seed 45, coverage matching); they are a guide, not a guarantee on video.

## Notes

- HEVC videos (e.g. bd_vid_0036) may not play in the browser, and 4K playback can stutter. Make a 1080p H.264 copy; boxes are stored relative to the frame, so they line up:
  `ffmpeg -i in.mp4 -vf scale=-2:1080 -c:v libx264 -crf 20 -an in_1080p.mp4` (a `_1080p` suffix is ignored when matching names).
- Tracking is a simple same-class overlap tracker in the browser, so every setting is instant; it is not ByteTrack.
- Thumbnails come from the playing video, not the 4K original.
- The paper reports a pilot using the trained baselines. Use `--max-seconds 20` to check a new setup before processing a full video.
