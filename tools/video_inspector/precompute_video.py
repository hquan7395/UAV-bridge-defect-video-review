#!/usr/bin/env python3
"""Precompute detections for the video inspector.

Runs both baselines on every `stride`-th frame of one video and writes a JSON file the
browser tool (inspector.html) loads next to the video. Tracking, thresholds, sampling
and the blur gate are all applied later in the browser, so this runs once per video.

Per processed frame it stores: frame index, timestamp (from the stream), sharpness
(variance of the Laplacian), view change vs the previous processed frame, whether a
keyframe falls since the previous processed frame, and each model's detections
[class_id, confidence, x1, y1, x2, y2] with box coordinates normalised to 0-1.

Example (WSL, from the project root):
  python tools/video_inspector/precompute_video.py \
      data/03_curated_dataset_bridge_videos/bd_vid_0001.mp4 \
      --out reports/video_inspector --stride 3
"""
import argparse, json, os, subprocess, sys, time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SEED45 = os.path.join(ROOT, 'reports/training/uav_dedup_background_ablation/repeat_seeds/seed_45')
DEFAULT_SIMPLE = os.path.join(SEED45, 'control/unweighted/weights/last.pt')
DEFAULT_COMPLEX = os.path.join(SEED45, 'backgrounds/weighted_resampled/weights/last.pt')


def keyframe_times(path):
    """Timestamps (s) of keyframes, via ffprobe; empty list if ffprobe is unavailable."""
    try:
        out = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-skip_frame', 'nokey',
             '-show_entries', 'frame=pts_time,best_effort_timestamp_time', '-of', 'csv=p=0', path],
            capture_output=True, text=True, timeout=600).stdout
        ts = []
        for line in out.splitlines():
            for tok in line.split(','):
                try:
                    ts.append(float(tok)); break
                except ValueError:
                    continue
        return sorted(ts)
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', default=os.path.join(ROOT, 'reports/video_inspector'))
    ap.add_argument('--stride', type=int, default=3, help='process every Nth frame (3 = about 10 fps for 30 fps video)')
    ap.add_argument('--simple', default=DEFAULT_SIMPLE)
    ap.add_argument('--complex', default=DEFAULT_COMPLEX, help="Full-recipe checkpoint (stored as 'Complex' in the JSON), or 'none' to run only the Simple model")
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.10)
    ap.add_argument('--iou', type=float, default=0.70, help='NMS IoU')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--max-seconds', type=float, default=None, help='stop after this much video (for a quick test)')
    a = ap.parse_args()

    from ultralytics import YOLO
    models = {'Simple': YOLO(a.simple)}
    if a.complex and a.complex.lower() != 'none':
        models['Complex'] = YOLO(a.complex)
    names = models['Simple'].names
    classes = [names[i] for i in sorted(names)]

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f'Cannot open {a.video} (for HEVC, check that your OpenCV/FFmpeg build supports it)')
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keys = keyframe_times(a.video)

    frames_out, batch_imgs, batch_meta = [], [], []
    prev_thumb, prev_t, ki = None, -1.0, 0
    t_decode = t_model = 0.0
    idx = -1
    t0 = time.time()

    def flush():
        nonlocal t_model
        if not batch_imgs:
            return
        tm = time.time()
        res = {m: mdl.predict(batch_imgs, imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=a.device,
                              half=a.device != 'cpu', verbose=False)
               for m, mdl in models.items()}
        t_model += time.time() - tm
        for j, meta in enumerate(batch_meta):
            d = {}
            for m, r in res.items():
                b = r[j].boxes
                xyxyn = b.xyxyn.cpu().numpy() if len(b) else np.zeros((0, 4))
                d[m] = [[int(c), round(float(s), 3)] + [round(float(v), 4) for v in xy]
                        for c, s, xy in zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), xyxyn)]
            meta['d'] = d
            frames_out.append(meta)
        batch_imgs.clear(); batch_meta.clear()

    while True:
        td = time.time()
        ok = cap.grab()
        if not ok:
            break
        idx += 1
        if idx % a.stride:
            t_decode += time.time() - td
            continue
        ok, frame = cap.retrieve()
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t_decode += time.time() - td
        if not ok:
            break
        t = round((t_ms / 1000.0) if t_ms > 0 or idx == 0 else idx / fps, 3)
        if a.max_seconds and t > a.max_seconds:
            break
        small = cv2.resize(frame, (640, int(640 * H / W)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        thumb = cv2.resize(gray, (160, int(160 * H / W)), interpolation=cv2.INTER_AREA).astype(np.float32)
        chg = 1.0 if prev_thumb is None else float(np.mean(np.abs(thumb - prev_thumb)) / 255.0)
        prev_thumb = thumb
        key = 0
        while ki < len(keys) and keys[ki] <= t + 1e-6:
            if keys[ki] > prev_t:
                key = 1
            ki += 1
        prev_t = t
        batch_imgs.append(frame)
        batch_meta.append({'i': idx, 't': t, 'blur': round(blur, 1), 'chg': round(chg, 4), 'key': key})
        if len(batch_imgs) >= a.batch:
            flush()
            done = idx / max(nframes, 1)
            print(f'\r{os.path.basename(a.video)}: {done:5.1%}  frames {len(frames_out)}  '
                  f'decode {t_decode:6.1f}s  models {t_model:6.1f}s', end='', flush=True)
    flush()
    cap.release()

    out = {
        'format': 'bridge-video-inspector/1',
        'video': os.path.basename(a.video), 'width': W, 'height': H, 'fps': round(fps, 3),
        'duration': frames_out[-1]['t'] if frames_out else 0, 'stride': a.stride,
        'settings': {'imgsz': a.imgsz, 'conf': a.conf, 'nms_iou': a.iou},
        'models': {m: os.path.relpath(p, ROOT) for m, p in [('Simple', a.simple), ('Complex', a.complex)] if m in models},
        'classes': classes,
        'timing_s': {'decode': round(t_decode, 1), 'models': round(t_model, 1), 'total': round(time.time() - t0, 1)},
        'frames': frames_out,
    }
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, os.path.splitext(os.path.basename(a.video))[0] + '.detections.json')
    with open(dst, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
    print(f'\nWrote {dst}: {len(frames_out)} frames; decode {t_decode:.1f}s, models {t_model:.1f}s, '
          f'total {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
