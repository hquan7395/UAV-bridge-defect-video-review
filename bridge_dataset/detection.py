"""Derive a standard Ultralytics detection dataset from prepared polygons."""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .data import CLASS_NAMES, ensure_separate_output, parse_label, sha256, write_csv


def box_row(polygon):
    """Return normalized YOLO xywh, clipping only accepted boundary roundoff."""
    bounds = polygon.bounds
    left, top, right, bottom = (min(1.0, max(0.0, value)) for value in bounds)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"Polygon at line {polygon.line} has a degenerate enclosing box.")
    return (polygon.class_id, left + width / 2, top + height / 2, width, height)


def prepare_detection(prepared, output):
    """Convert a prepared polygon split, grouping exact duplicates by image hash."""
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    ensure_separate_output(output, prepared)
    if output.exists():
        raise FileExistsError(f"Prepared destination already exists: {output}")
    if (prepared / "INCOMPLETE.txt").exists():
        raise ValueError(f"Polygon preparation is incomplete: {prepared}")
    source_manifest = prepared / "split_manifest.json"
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    tolerance = source["coordinate_tolerance"]
    groups = defaultdict(Counter)
    for record in source["samples"]:
        groups[record["image_sha256"]][record["split"]] += 1
    assignments = {
        digest: max(votes, key=lambda split: (votes[split], split == "train"))
        for digest, votes in groups.items()
    }
    if set(assignments.values()) != {"train", "val"}:
        raise ValueError("Grouping exact duplicates would leave an empty split.")

    records, labels, class_counts = [], {}, defaultdict(Counter)
    clipped = 0
    for record in source["samples"]:
        stem = record["stem"]
        previous = record["split"]
        split = assignments[record["image_sha256"]]
        name = Path(record["destination_image"].replace("\\", "/")).name
        image = prepared / "images" / previous / name
        label = prepared / "labels" / previous / f"{stem}.txt"
        if sha256(label) != record["label_sha256"]:
            raise ValueError(f"Prepared polygon label changed since export: {label}")
        polygons, status, issues, _ = parse_label(label, stem, tolerance)
        if status not in {"valid", "empty"} or len(polygons) != record["instances"]:
            details = ", ".join(issue.code for issue in issues)
            raise ValueError(f"Could not recover every polygon from {label}: {details}")
        rows = [box_row(polygon) for polygon in polygons]
        clipped += sum(min(p.bounds) < 0 or max(p.bounds) > 1 for p in polygons)
        image_path = f"images/{split}/{name}"
        label_path = f"labels/{split}/{stem}.txt"
        labels[label_path] = rows
        class_counts[split].update(row[0] for row in rows)
        records.append({
            "stem": stem, "polygon_split": previous, "split": split,
            "polygon_image": str(image), "polygon_label": str(label),
            "image": image_path, "label": label_path,
            "image_sha256": record["image_sha256"], "boxes": len(rows),
        })
    if len(labels) != len(records):
        raise ValueError("Duplicate destination label paths in the polygon manifest.")

    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE.txt"
    marker.write_text("Detection preparation or verification is in progress.\n", encoding="utf-8")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
    for record in records:
        destination = output / record["image"]
        shutil.copyfile(record["polygon_image"], destination)
        if sha256(destination) != record["image_sha256"]:
            raise ValueError(f"Copied image does not match the polygon manifest: {destination}")
        rows = labels[record["label"]]
        (output / record["label"]).write_text(
            "".join(" ".join(str(value) for value in row) + "\n" for row in rows),
            encoding="utf-8",
        )
    data = {"train": "images/train", "val": "images/val", "names": CLASS_NAMES}
    # With no path override, Ultralytics resolves paths relative to data.yaml.
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    from ultralytics import __version__
    from ultralytics.data.dataset import YOLODataset
    import numpy as np

    splits = {}
    for split in ("train", "val"):
        expected = {str(output / r["image"]): labels[r["label"]] for r in records if r["split"] == split}
        loaded = YOLODataset(
            img_path=str(output / data[split]), data={"nc": len(CLASS_NAMES), **data},
            task="detect", imgsz=640, batch_size=1, augment=False, cache=False,
        )
        if {label["im_file"] for label in loaded.labels} != expected.keys():
            raise ValueError(f"Ultralytics image set differs from the manifest in {split}.")
        for label in loaded.labels:
            rows = np.column_stack((label["cls"], label["bboxes"]))
            reference = np.asarray(expected[label["im_file"]], dtype=np.float32).reshape(-1, 5)
            if label["segments"] or Counter(map(tuple, rows)) != Counter(map(tuple, reference)):
                raise ValueError(f"Ultralytics changed detection rows for {label['im_file']}.")
        splits[split] = {
            "images": len(loaded), "boxes": sum(class_counts[split].values()),
            "class_counts": {name: class_counts[split][key] for key, name in CLASS_NAMES.items()},
            "unique_image_hashes": len({r["image_sha256"] for r in records if r["split"] == split}),
        }
    overlap = {r["image_sha256"] for r in records if r["split"] == "train"} & {
        r["image_sha256"] for r in records if r["split"] == "val"
    }
    if overlap:
        raise ValueError("An exact image hash crosses detection splits.")
    result = {
        "status": "passed", "dataset_yaml": str(output / "data.yaml"),
        "polygon_manifest": str(source_manifest),
        "box_rule": "Tight axis-aligned polygon bounds, clipped to [0, 1] after polygon validation",
        "boxes_with_boundary_roundoff_clipped": clipped,
        "split_rule": "Keep each exact image hash in its most common original split, favoring train on ties",
        "images_moved_between_splits": sum(r["polygon_split"] != r["split"] for r in records),
        "cross_split_exact_image_hashes": len(overlap), "ultralytics_version": __version__,
        "splits": splits,
    }
    write_csv(output / "split_manifest.csv", records, list(records[0]))
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    marker.unlink()
    return result
