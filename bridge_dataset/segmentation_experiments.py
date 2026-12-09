"""Train and compare the UAV segmentation counterparts of the box experiments."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bridge_yolo_seg_matched"
BOX_DATA = ROOT / "data" / "bridge_yolo_detect"
RUNS = ROOT / "reports" / "training"
INITIALIZATION = RUNS / "segmentation_initialization"
COCO = ROOT / "yolo11n-seg.pt"
BATCH = 8
TRAIN_MAX_DET = 50
EVAL_MAX_DET = 300

RUN_CONFIGS = {
    "40_960": dict(epochs=40, patience=12, imgsz=960),
    "pooled_40_960": dict(epochs=40, patience=12, imgsz=960),
    "four_class_40_960": dict(epochs=40, patience=12, imgsz=960),
    "80_960": dict(epochs=80, patience=20, imgsz=960),
    "80_1280": dict(epochs=80, patience=20, imgsz=1280),
    "weighted_80_1280": dict(epochs=80, patience=20, imgsz=1280, cls_pw=0.5),
    "native_1280": dict(epochs=7, patience=4, imgsz=1280, tile=1280),
}
EXTERNAL = {
    "pooled_40_960": "roboflow_yolo11n_pretrain",
    "four_class_40_960": "roboflow_yolo11n_four_class_pretrain",
}
EXTERNAL_INIT = INITIALIZATION / "provenance.json"
REPORT = RUNS / "uav_segmentation_comparison.json"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def prepare():
    """Export original polygons to the existing box experiment's split and verify the files."""
    import shutil

    with (BOX_DATA / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    DATA.mkdir(exist_ok=True)
    marker = DATA / "INCOMPLETE.txt"
    marker.touch()
    counts = {split: Counter() for split in ("train", "val")}
    class_counts = {split: Counter() for split in counts}
    split_by_hash = {}

    for row in rows:
        split, sha = row["split"], row["image_sha256"]
        if split_by_hash.setdefault(sha, split) != split:
            raise ValueError(f"Exact image duplicate crosses the split: {row['stem']}")
        polygon = ROOT / "data" / "bridge_yolo" / "labels" / row["polygon_split"] / (row["stem"] + ".txt")
        content = polygon.read_bytes()
        labels = [line.split() for line in content.splitlines() if line.strip()]
        if len(labels) != int(row["boxes"]):
            raise ValueError(f"Unexpected polygon count: {polygon}")
        for label in labels:
            if len(label) < 7 or len(label) % 2 != 1 or int(label[0]) not in range(8):
                raise ValueError(f"Invalid segmentation row: {polygon}")
            class_counts[split][int(label[0])] += 1

        image = DATA / row["image"]
        image.parent.mkdir(parents=True, exist_ok=True)
        if not image.is_file() or digest(image) != sha:
            shutil.copyfile(BOX_DATA / row["image"], image)
            if digest(image) != sha:
                raise ValueError(f"Image hash differs from matched split: {image}")
        label = DATA / row["label"]
        label.parent.mkdir(parents=True, exist_ok=True)
        if not label.is_file() or label.read_bytes() != content:
            label.write_bytes(content)
        counts[split].update(images=1, polygons=len(labels))

    shutil.copyfile(BOX_DATA / "data.yaml", DATA / "data.yaml")
    shutil.copyfile(BOX_DATA / "split_manifest.csv", DATA / "split_manifest.csv")
    summary = {
        split: {
            **count,
            "unique_image_hashes": sum(value == split for value in split_by_hash.values()),
            "class_counts": dict(sorted(class_counts[split].items())),
        }
        for split, count in counts.items()
    }
    write_json(DATA / "verification.json", summary)
    marker.unlink()
    print(summary, flush=True)


def run_directory(name):
    run_name = f"uav_yolo11n_seg_{name}"
    primary = RUNS / run_name
    # A run started through the Ultralytics CLI with a relative project is under runs/segment.
    cli = ROOT / "runs" / "segment" / "reports" / "training" / run_name
    return cli if not primary.exists() and cli.exists() else primary


def best_weights(name):
    return run_directory(name) / "weights" / "best.pt"


def initialize_transfer(name):
    import torch
    from ultralytics import YOLO

    destination = INITIALIZATION / f"{name}.pt"
    source = RUNS / EXTERNAL[name] / "weights" / "best.pt"
    segment = YOLO(COCO)
    detector = YOLO(source)
    segment_layers, detect_layers = segment.model.model, detector.model.model
    if segment.task != "segment" or detector.task != "detect" or len(segment_layers) != len(detect_layers):
        raise ValueError("Expected matched YOLO11n segmentation and detection architectures.")
    for dst, src in zip(segment_layers[:-1], detect_layers[:-1], strict=True):
        if type(dst) is not type(src):
            raise TypeError(f"Incompatible feature layers: {type(dst)} and {type(src)}")
        dst.load_state_dict(src.state_dict(), strict=True)

    # Preserve the complete COCO segmentation head. The trainer adapts the class outputs to UAV classes.
    INITIALIZATION.mkdir(parents=True, exist_ok=True)
    torch.save({"model": segment.model.cpu(), "train_args": {"task": "segment"}}, destination)
    restored = YOLO(destination).model.model
    for expected, actual in zip(segment_layers.state_dict().values(), restored.state_dict().values(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    head = YOLO(COCO).model.model[-1]
    for key, tensor in restored[-1].state_dict().items():
        torch.testing.assert_close(head.state_dict()[key], tensor, rtol=0, atol=0)

    provenance = json.loads(EXTERNAL_INIT.read_text()) if EXTERNAL_INIT.exists() else {}
    provenance[name] = {
        "feature_layers": list(range(len(segment_layers) - 1)),
        "source": str(source.relative_to(ROOT)),
        "source_sha256": digest(source),
        "mask_initialization_sha256": digest(COCO),
        "initialization": str(destination.relative_to(ROOT)),
        "initialization_sha256": digest(destination),
    }
    write_json(EXTERNAL_INIT, provenance)
    return destination


def train(name):
    from ultralytics import YOLO
    from ultralytics.data.base import BaseDataset

    from .train_native_tiles import check_exact_tile_cache

    model = initialize_transfer(name) if name in EXTERNAL else COCO
    config = RUN_CONFIGS[name]
    tile = config.get("tile")
    augmentation = (
        dict(mosaic=0.0, scale=0.0, translate=0.0, close_mosaic=0, warmup_epochs=0.27, plots=False)
        if tile
        else {}
    )
    cache_check = patch.object(BaseDataset, "check_cache_ram", check_exact_tile_cache) if tile else nullcontext()
    with cache_check:
        YOLO(model).train(
            data=str(DATA / "data.yaml"),
            project=str(RUNS),
            name=run_directory(name).name,
            batch=BATCH,
            device=0,
            workers=0 if tile else 4,
            seed=42,
            cache="ram",
            max_det=TRAIN_MAX_DET,
            **config,
            **augmentation,
        )


def evaluate(name, imgsz, tile):
    import numpy as np
    import ultralytics
    from ultralytics import YOLO

    weights = best_weights(name)
    target = RUNS / "segmentation_validation"
    mode = "native" if tile else "whole"
    metrics = YOLO(weights).val(
        data=str(DATA / "data.yaml"),
        project=str(target),
        name=f"{name}_{mode}_{imgsz}",
        exist_ok=True,
        imgsz=imgsz,
        tile=tile or False,
        batch=BATCH,
        workers=0,
        device=0,
        quantize=16,
        max_det=EVAL_MAX_DET,
        conf=0.001,
        iou=0.7,
        plots=False,
    )

    def average_precision(metric):
        return {"mAP50": float(metric.map50), "mAP50_95": float(metric.map)}

    log = weights.parents[1] / "results.csv"
    with log.open(newline="", encoding="utf-8") as handle:
        rows = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    best = max(
        reversed(rows),
        key=lambda row: row["metrics/mAP50-95(B)"] + row["metrics/mAP50-95(M)"],
    )
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {
        "ultralytics_version": ultralytics.__version__,
        "dataset": str((DATA / "data.yaml").relative_to(ROOT)),
        "dataset_verification": json.loads((DATA / "verification.json").read_text()),
        "training_batch": BATCH,
        "training_max_det": TRAIN_MAX_DET,
        "evaluation_batch": BATCH,
        "evaluation_max_det": EVAL_MAX_DET,
        "evaluation_conf": 0.001,
        "evaluation_nms_iou": 0.7,
        "checkpoint_selection": "Sum of box and mask mAP50-95 during training validation",
        "seed": 42,
        "runs": {},
    }
    run = report["runs"].setdefault(name, {})
    run.update(
        config=RUN_CONFIGS[name],
        epochs_completed=int(rows[-1]["epoch"]),
        best_epoch_from_log=int(best["epoch"]),
        cumulative_training_seconds=rows[-1]["time"],
        checkpoint=str(weights.relative_to(ROOT)),
    )
    if name in EXTERNAL:
        run["transfer"] = json.loads(EXTERNAL_INIT.read_text())[name]
    per_class = {
        row["Class"]: {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
        for row in metrics.summary(decimals=6)
    }
    for i, class_id in enumerate(metrics.seg.ap_class_index):
        per_class[metrics.names[class_id]].update(
            mask_AP50=float(metrics.seg.ap50[i]),
            mask_AP50_95=float(metrics.seg.ap[i]),
        )
    run.setdefault("evaluation", {})[f"{mode}_{imgsz}"] = {
        "box": average_precision(metrics.box),
        "mask": average_precision(metrics.seg),
        "per_class": list(per_class.values()),
        "validator_speed_ms": {key: float(value) for key, value in metrics.speed.items()},
    }
    write_json(REPORT, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "evaluate"))
    parser.add_argument("run", nargs="?", choices=RUN_CONFIGS)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--tile", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
        return
    if args.run is None:
        parser.error(f"{args.phase} requires a run name")
    if not (DATA / "data.yaml").is_file() or (DATA / "INCOMPLETE.txt").exists():
        parser.error("Segmentation data export is incomplete. Run the prepare phase first.")
    if args.phase == "train":
        train(args.run)
    else:
        evaluate(args.run, args.imgsz, args.tile)


if __name__ == "__main__":
    main()
