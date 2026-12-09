"""Prepare the Roboflow bridge export for detection pretraining."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

import yaml

from .data import IMAGE_SUFFIXES, Polygon, ensure_separate_output, write_csv
from .detection import box_row


UAV_CLASS_ALIASES = {"crack": "Crack", "exposed-bar": "ExposedRebars", "spalling": "Spalling"}


def convert_row(line, line_number, class_count, *, keep_classes=False):
    tokens = line.split()
    class_id = int(tokens[0])
    coordinates = list(map(float, tokens[1:]))
    if not 0 <= class_id < class_count or not all(math.isfinite(v) and 0 <= v <= 1 for v in coordinates):
        raise ValueError(f"Invalid class or coordinate at line {line_number}.")
    output_id = class_id if keep_classes else 0
    if len(coordinates) == 4:
        x, y, width, height = coordinates
        if (width <= 0 or height <= 0 or min(x-width/2, y-height/2) < -1e-5
                or max(x+width/2, y+height/2) > 1+1e-5):
            raise ValueError(f"Invalid box at line {line_number}.")
        return (output_id, *coordinates), False
    if len(coordinates) < 6 or len(coordinates) % 2:
        raise ValueError(f"Invalid polygon at line {line_number}.")
    vertices = list(zip(coordinates[::2], coordinates[1::2]))
    return box_row(Polygon(output_id, vertices, line_number, 0.0)), True


def prepare(source, output, overlap_report, *, keep_classes=False):
    source, output = source.resolve(), output.resolve()
    ensure_separate_output(output, source)
    metadata = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    names = metadata["names"]
    if set(names) != {"crack", "exposed-bar", "spalling", "stain"}:
        raise ValueError(f"Expected the original-resolution Roboflow four-class export: {names}")
    export_names = (
        {index: UAV_CLASS_ALIASES.get(name, name) for index, name in enumerate(names)}
        if keep_classes else {0: "Defect"}
    )
    overlap = json.loads(overlap_report.read_text(encoding="utf-8"))
    excluded = {
        Path(candidate["external"]).resolve()
        for candidate in overlap["exact_matches"] + overlap["visual_candidates"]
    }
    subsets = {"train": "train", "valid": "val"}
    samples, conversions = {}, {}
    for original_split, split in subsets.items():
        folder = source / original_split
        images = sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if {p.stem for p in images} != {p.stem for p in (folder / "labels").glob("*.txt")}:
            raise ValueError(f"Images and label stems differ in {folder}.")
        for image in images:
            label = folder / "labels" / f"{image.stem}.txt"
            boxes = []
            polygon_count = 0
            for index, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if not line.strip():
                    continue
                row, polygon = convert_row(line, index, len(names), keep_classes=keep_classes)
                boxes.append(row)
                polygon_count += polygon
            unique = list(dict.fromkeys(boxes))
            status = "included"
            if image in excluded:
                status = "overlap_candidate"
            elif not boxes:
                status = "empty_label"
            samples[image] = {
                "source_image": str(image), "source_label": str(label), "split": split, "status": status,
                "source_rows": len(boxes), "converted_polygons": polygon_count,
                "identical_boxes_after_mapping": len(boxes) - len(unique),
                "exported_boxes": len(unique) if status == "included" else 0,
            }
            if status == "included":
                conversions[image] = unique

    output.mkdir(parents=True, exist_ok=False)
    marker = output / "INCOMPLETE.txt"
    marker.touch()
    for split in subsets.values():
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
    for image, boxes in conversions.items():
        split = samples[image]["split"]
        shutil.copyfile(image, output / "images" / split / image.name)
        (output / "labels" / split / f"{image.stem}.txt").write_text(
            "".join(" ".join(map(str, row)) + "\n" for row in boxes), encoding="utf-8"
        )
    data = {"train": "images/train", "val": "images/val", "names": export_names}
    (output / "data.yaml").write_text(yaml.safe_dump(data))

    from ultralytics.data.dataset import YOLODataset

    totals = {}
    for split in subsets.values():
        loaded = YOLODataset(img_path=str(output / data[split]), data={**data, "nc": len(export_names)}, task="detect")
        split_rows = [row for row in samples.values() if row["split"] == split]
        totals[split] = {
            "images": sum(row["status"] == "included" for row in split_rows),
            "boxes": sum(row["exported_boxes"] for row in split_rows),
            "polygon_boxes": sum(row["converted_polygons"] for row in split_rows if row["status"] == "included"),
            "excluded_empty_label": sum(row["status"] == "empty_label" for row in split_rows),
            "excluded_overlap_candidate": sum(row["status"] == "overlap_candidate" for row in split_rows),
        }
        if len(loaded) != totals[split]["images"] or sum(len(row["cls"]) for row in loaded.labels) != totals[split]["boxes"]:
            raise ValueError(f"Ultralytics changed the expected image or box count for {split}.")
        if keep_classes:
            expected_classes = Counter(
                row[0] for image, boxes in conversions.items() if samples[image]["split"] == split for row in boxes
            )
            loaded_classes = Counter(int(c.item()) for label in loaded.labels for c in label["cls"])
            if loaded_classes != expected_classes or loaded_classes.keys() != export_names.keys():
                raise ValueError(f"Missing or changed classes in {split}: {loaded_classes}")
            totals[split]["class_counts"] = {name: loaded_classes[index] for index, name in export_names.items()}
    records = list(samples.values())
    write_csv(output / "manifest.csv", records, list(records[0]))
    (output / "verification.json").write_text(json.dumps(totals, indent=2) + "\n")
    marker.unlink()
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlap-report", type=Path, required=True)
    parser.add_argument(
        "--keep-classes", action="store_true",
        help="Retain the four source categories and use UAV class names for the three clear matches.",
    )
    args = parser.parse_args()
    prepare(args.source, args.output, args.overlap_report, keep_classes=args.keep_classes)


if __name__ == "__main__":
    main()
