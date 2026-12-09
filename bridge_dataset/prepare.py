"""Deterministic, image-level splitting with byte-preserving copies."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import shutil
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from .data import CLASS_NAMES, class_counts, ensure_separate_output, parse_label, sha256, write_csv


def split_assignments(stems, train_ratio=0.8, val_ratio=0.2, seed=42):
    """Sort, seeded shuffle, floor(N * train_ratio); remainder goes to val."""
    if not all(math.isfinite(r) and 0 < r < 1 for r in (train_ratio, val_ratio)):
        raise ValueError("Both ratios must be finite and strictly between 0 and 1.")
    if not math.isclose(train_ratio + val_ratio, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Train and validation ratios must sum to 1.")
    ordered = sorted(stems, key=lambda s: (s.casefold(), s))
    if len({s.casefold() for s in ordered}) != len(ordered):
        raise ValueError("Duplicate stems would cause destination filename collisions.")
    random.Random(seed).shuffle(ordered)
    ntrain = math.floor(len(ordered) * train_ratio)
    if not 0 < ntrain < len(ordered):
        raise ValueError("This dataset size and ratio produce an empty split; need at least two images and nonempty splits.")
    return {stem: "train" if index < ntrain else "val" for index, stem in enumerate(ordered)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_prepared(output, check_ultralytics=True):
    output = Path(output).resolve()
    manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    _require(Path(data["path"]).resolve() == output, "YAML path does not resolve to prepared dataset.")
    _require(data["train"] == "images/train" and data["val"] == "images/val", "Unexpected YAML split paths.")
    _require(data["names"] == CLASS_NAMES, "YAML class mapping differs from requested mapping.")
    records = manifest["samples"]
    stems = [r["stem"] for r in records]
    _require(set(stems) == set(manifest["eligible_stems"]) and len(stems) == len(set(stems)), "Manifest does not contain each eligible sample exactly once.")
    expected = split_assignments(stems, manifest["train_ratio"], manifest["val_ratio"], manifest["seed"])
    _require(all(expected[r["stem"]] == r["split"] for r in records), "Seeded assignments are not reproducible.")
    actual = {}
    for split in ("train", "val"):
        actual[split] = {p.stem for p in (output / "images" / split).iterdir() if p.is_file()}
        _require(actual[split] == {r["stem"] for r in records if r["split"] == split}, f"Unexpected images in {split}.")
        _require({p.stem for p in (output / "labels" / split).glob("*.txt")} == actual[split], f"Unpaired labels in {split}.")
        expected_images = {Path(r["destination_image"]).name for r in records if r["split"] == split}
        _require({p.name for p in (output / "images" / split).iterdir()} == expected_images, f"Unexpected image filenames in {split}.")
    _require(not actual["train"] & actual["val"], "Train/validation stems overlap.")
    _require(actual["train"] | actual["val"] == set(stems), "Split union differs from eligible samples.")
    expected_instances = defaultdict(int)
    for record in records:
        for kind in ("image", "label"):
            destination = Path(record[f"destination_{kind}"])
            _require(destination.is_relative_to(output), "Manifest destination is outside prepared dataset.")
            _require(destination.parent == output / ("images" if kind == "image" else "labels") / record["split"], "Manifest destination has incorrect directory.")
            _require(sha256(destination) == sha256(record[f"source_{kind}"]) == record[f"{kind}_sha256"], f"Source or copied {kind} changed: {record['stem']}.")
        polygons, status, issues, _ = parse_label(record["destination_label"], coordinate_tolerance=manifest["coordinate_tolerance"])
        _require(status in {"valid", "empty"} and not any(i.severity == "error" for i in issues), f"Prepared label failed to load: {record['stem']}.")
        _require(len(polygons) == record["instances"], f"Annotation count changed: {record['stem']}.")
        expected_instances[record["split"]] += len(polygons)
    ultralytics = {"status": "skipped", "reason": "Ultralytics is not installed; shared polygon parser and YAML checks passed."}
    if not check_ultralytics:
        ultralytics["reason"] = "Disabled explicitly."
    elif importlib.util.find_spec("ultralytics") is not None:
        # Direct dataset construction avoids check_det_dataset's font-download helper.
        from ultralytics import __version__
        from ultralytics.data.dataset import YOLODataset
        loaded_counts = {}
        for split in ("train", "val"):
            loaded = YOLODataset(img_path=str(output / "images" / split), data=data, task="segment", imgsz=640, batch_size=1, augment=False, cache=False)
            _require(len(loaded) == len(actual[split]), f"Ultralytics omitted images in {split}.")
            count = sum(len(label["cls"]) for label in loaded.labels)
            segments = sum(len(label["segments"]) for label in loaded.labels)
            _require(count == segments == expected_instances[split], f"Ultralytics omitted or changed annotation rows in {split}; inspect its loader messages (including duplicate-row removal).")
            loaded_counts[split] = {"images": len(loaded), "instances": count, "segments": segments}
        ultralytics = {"status": "passed", "version": __version__, "splits": loaded_counts}
        for record in records:
            for kind in ("image", "label"):
                _require(sha256(record[f"destination_{kind}"]) == record[f"{kind}_sha256"], f"Ultralytics changed a prepared {kind}: {record['stem']}.")
    result = {"status": "passed", "train_images": len(actual["train"]), "val_images": len(actual["val"]),
              "checks": ["disjoint_stems", "union_equals_eligible_samples", "every_image_has_label", "image_and_label_bytes_unchanged", "seed_reproduces_assignments", "yaml_paths_and_names", "prepared_polygon_labels_load"],
              "ultralytics": ultralytics,
              "exact_duplicate_groups": len(manifest["duplicate_image_groups"]),
              "duplicate_groups_crossing_splits": sum(group["crosses_splits"] for group in manifest["duplicate_image_groups"])}
    (output / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def prepare_dataset(dataset, output, train_ratio=0.8, val_ratio=0.2, seed=42, exclude_stems=(), check_ultralytics=True):
    output = Path(output).resolve()
    ensure_separate_output(output, Path(dataset.source))
    if output.exists():
        raise FileExistsError(f"Prepared destination already exists; choose a new --output directory: {output}")
    exclusions = {stem.casefold() for stem in exclude_stems}
    known = {s.stem.casefold() for s in dataset.samples}
    if exclusions - known:
        raise ValueError(f"Unknown exclusion stems: {sorted(exclusions - known)}")
    blockers = [i for i in dataset.errors if not i.stem or i.stem.casefold() not in exclusions]
    if blockers:
        examples = "; ".join(f"{i.stem or 'dataset'}:{i.line or '-'} {i.code}" for i in blockers[:8])
        raise ValueError(f"Preparation blocked by {len(blockers)} loading/annotation errors. No samples silently excluded. {examples}")
    eligible = [s for s in dataset.samples if s.stem.casefold() not in exclusions]
    _require(all(s.eligible for s in eligible), "Ineligible sample remains; use an explicit exclusion or correct the source separately.")
    assignments = split_assignments([s.stem for s in eligible], train_ratio, val_ratio, seed)
    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE.txt"
    marker.write_text("Preparation or verification is in progress. Do not use until this marker is removed.\n", encoding="utf-8")
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (output / kind / split).mkdir(parents=True)
    records = []
    for sample in eligible:
        split = assignments[sample.stem]
        source_image, source_label = Path(sample.images[0]), Path(sample.labels[0])
        destination_image = output / "images" / split / source_image.name
        destination_label = output / "labels" / split / (source_image.stem + ".txt")
        record = {"stem": sample.stem, "split": split, "train_ratio": train_ratio, "val_ratio": val_ratio, "seed": seed,
                  "source_image": str(source_image), "source_label": str(source_label),
                  "destination_image": str(destination_image), "destination_label": str(destination_label),
                  "image_sha256": sha256(source_image), "label_sha256": sha256(source_label),
                  "label_status": sample.label_status, "instances": len(sample.polygons)}
        for source, destination in ((source_image, destination_image), (source_label, destination_label)):
            # Exclusive creation protects against both collisions and concurrent writers.
            with source.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        records.append(record)
    duplicates = defaultdict(list)
    for record in records:
        duplicates[record["image_sha256"]].append(record)
    duplicate_groups = [{"stems": [r["stem"] for r in group], "splits": sorted({r["split"] for r in group}), "crosses_splits": len({r["split"] for r in group}) > 1} for group in duplicates.values() if len(group) > 1]
    exclusions_record = [{"stem": s.stem, "images": s.images, "labels": s.labels, "reason": "Explicit --exclude-stem", "issues": [asdict(i) for i in dataset.issues if i.stem == s.stem]} for s in dataset.samples if s.stem.casefold() in exclusions]
    counts = {split: class_counts([s for s in eligible if assignments[s.stem] == split]) for split in ("train", "val")}
    manifest = {"source": dataset.source, "output": str(output), "train_ratio": train_ratio, "val_ratio": val_ratio, "seed": seed,
                "rounding": "floor(N * train_ratio) train images; all remaining images to validation",
                "coordinate_tolerance": dataset.summary["coordinate_tolerance"],
                "eligible_stems": sorted(assignments), "samples": records, "exclusions": exclusions_record,
                "class_counts": counts, "duplicate_image_groups": duplicate_groups,
                "cautions": ["Random image split does not guarantee independence by bridge, flight, or physical defect.", "Empty label files are candidate negatives, not verified negatives.", "Counts describe annotation rows, not unique physical defects."]}
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(output / "split_manifest.csv", records, list(records[0]))
    write_csv(output / "split_class_counts.csv", [{"split": split, **row} for split, rows in counts.items() for row in rows], ["split", "class_id", "class_name", "images", "instances"])
    data = {"path": output.as_posix(), "train": "images/train", "val": "images/val", "names": CLASS_NAMES}
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    result = verify_prepared(output, check_ultralytics=check_ultralytics)
    marker.unlink()
    return result
