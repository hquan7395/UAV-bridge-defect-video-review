"""Shared polygon loading, recursive discovery, and visualization tables."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from PIL import Image

CLASS_NAMES = {
    0: "Crack", 1: "ACrack", 2: "Efflorescence", 3: "WConccor",
    4: "Spalling", 5: "Wetspot", 6: "Rust", 7: "ExposedRebars",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".mpo", ".dng", ".heic", ".pfm"}
CLASS_FILES = {"classes.txt", "obj.names", "classes.names", "predefined_classes.txt"}


@dataclass
class Issue:
    severity: str
    code: str
    stem: str = ""
    path: str = ""
    line: int | None = None
    detail: str = ""


@dataclass
class Polygon:
    class_id: int
    vertices: list[tuple[float, float]]
    line: int
    area: float

    @property
    def bounds(self):
        xs, ys = zip(*self.vertices)
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Sample:
    stem: str
    images: list[str]
    labels: list[str]
    width: int | None = None
    height: int | None = None
    label_status: str = "missing"
    polygons: list[Polygon] = field(default_factory=list)
    formats: dict[str, int] = field(default_factory=dict)
    eligible: bool = False


@dataclass
class Dataset:
    source: str
    samples: list[Sample]
    issues: list[Issue]
    metadata: list[dict]
    summary: dict

    @property
    def errors(self):
        return [issue for issue in self.issues if issue.severity == "error"]


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(path: str | Path, stem: str | None = None, coordinate_tolerance: float = 1e-12):
    """Return (polygons, status, issues, row-format counts); never repair rows."""
    path = Path(path)
    if not math.isfinite(coordinate_tolerance) or not 0 <= coordinate_tolerance <= 1e-6:
        raise ValueError("Coordinate tolerance must be finite and between 0 and 1e-6.")
    stem = stem or path.stem
    issues, polygons, formats = [], [], Counter()

    def issue(code, detail, line=None, severity="error"):
        issues.append(Issue(severity, code, stem, str(path), line, detail))

    if not path.is_file():
        issue("missing_label", "Label file is missing.")
        return polygons, "missing", issues, {}
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        issue("unreadable_label", str(exc))
        return polygons, "invalid", issues, {}
    if not content.strip():
        issue("candidate_negative", "Empty label: candidate negative, not a verified negative.", severity="warning")
        return polygons, "empty", issues, {"empty_label": 1}

    seen = {}
    for line_no, row in enumerate(content.splitlines(), 1):
        tokens = row.split()
        if not tokens:
            continue
        signature = tuple(tokens)
        if signature in seen:
            issue("repeated_row", f"Repeated annotation row; first seen at line {seen[signature]}. Retained.", line_no, "warning")
        else:
            seen[signature] = line_no
        ncoords = len(tokens) - 1
        row_format = "bbox_like" if ncoords == 4 else ("segmentation_polygon" if ncoords >= 6 and ncoords % 2 == 0 else "malformed")
        formats[row_format] += 1
        if not re.fullmatch(r"[+-]?\d+", tokens[0]):
            issue("invalid_class", "Class ID must be an integer token.", line_no)
            continue
        class_id = int(tokens[0])
        if class_id not in CLASS_NAMES:
            issue("unknown_class", f"Class ID {class_id} is outside 0..7.", line_no)
            continue
        if row_format != "segmentation_polygon":
            issue("invalid_format", f"Found {row_format} row with {ncoords} coordinates; need at least 3 x/y pairs.", line_no)
            continue
        try:
            coords = [float(value) for value in tokens[1:]]
        except ValueError:
            issue("nonnumeric_coordinate", "Coordinates must be numbers.", line_no)
            continue
        if not all(math.isfinite(value) and -coordinate_tolerance <= value <= 1 + coordinate_tolerance for value in coords):
            issue("invalid_coordinate", "Coordinates must be finite and in [0, 1].", line_no)
            continue
        if not all(0 <= value <= 1 for value in coords):
            issue("coordinate_roundoff", f"Boundary roundoff within {coordinate_tolerance:g}; original coordinates retained.", line_no, "warning")
        vertices = list(zip(coords[::2], coords[1::2]))
        if len(set(vertices)) < 3:
            issue("too_few_vertices", "Need at least three distinct vertices.", line_no)
            continue
        area = abs(math.fsum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(vertices, vertices[1:] + vertices[:1]))) / 2
        if area == 0:
            issue("zero_area", "Polygon has zero shoelace area.", line_no)
            continue
        polygons.append(Polygon(class_id, vertices, line_no, area))
    status = "invalid" if any(i.severity == "error" for i in issues) else "valid"
    return polygons, status, issues, dict(formats)


def inspect_metadata(files: list[Path]):
    records, issues = [], []
    for path in sorted(set(files), key=lambda p: p.as_posix().casefold()):
        if path.suffix.lower() not in {".yaml", ".yml", ".json", ".names"} and path.name.lower() not in CLASS_FILES:
            continue
        record = {"path": str(path), "names": None, "status": "no_class_mapping"}
        try:
            if path.name.lower() in CLASS_FILES or path.suffix.lower() == ".names":
                names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                data = {"names": names}
            else:
                data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                names = data.get("names", data.get("classes")) if isinstance(data, dict) else None
                if names is None and isinstance(data, dict) and "categories" in data:
                    names = {item["id"]: item["name"] for item in data["categories"]}
            if names is not None:
                if isinstance(names, list):
                    mapping = {i: value for i, value in enumerate(names)}
                elif isinstance(names, dict):
                    if any(not re.fullmatch(r"\d+", str(key)) for key in names):
                        raise ValueError("Class mapping keys must be integer IDs.")
                    mapping = {int(key): value for key, value in names.items()}
                else:
                    raise ValueError("Unrecognized class mapping structure.")
                record["names"] = mapping
                record["status"] = "matches" if mapping == CLASS_NAMES else "conflict"
                if mapping != CLASS_NAMES:
                    issues.append(Issue("error", "metadata_conflict", path=str(path), detail=f"Declared class mapping {mapping!r} conflicts with expected mapping. No labels remapped."))
            if isinstance(data, dict) and "nc" in data and data["nc"] != len(CLASS_NAMES):
                record["status"] = "conflict"
                issues.append(Issue("error", "metadata_conflict", path=str(path), detail=f"Declared nc={data['nc']} differs from 8."))
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            record["status"] = "unreadable"
            issues.append(Issue("error", "metadata_unreadable", path=str(path), detail=str(exc)))
        records.append(record)
    return records, issues


def class_counts(samples):
    rows = []
    for class_id, name in CLASS_NAMES.items():
        counts = [sum(p.class_id == class_id for p in sample.polygons) for sample in samples]
        rows.append({"class_id": class_id, "class_name": name, "images": sum(c > 0 for c in counts), "instances": sum(counts)})
    return rows


def load_dataset(source: str | Path, metadata_paths=(), coordinate_tolerance: float = 1e-12) -> Dataset:
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source}")
    files = sorted((p.resolve() for p in source.rglob("*") if p.is_file()), key=lambda p: (p.as_posix().casefold(), p.as_posix()))
    images, labels = defaultdict(list), defaultdict(list)
    for path in files:
        if path.suffix.lower() in IMAGE_SUFFIXES:
            images[path.stem.casefold()].append(path)
        elif path.suffix.lower() == ".txt" and path.name.lower() not in CLASS_FILES:
            labels[path.stem.casefold()].append(path)
    metadata, issues = inspect_metadata(files + [Path(p).resolve() for p in metadata_paths])
    samples = []
    if not images:
        issues.append(Issue("error", "no_images", path=str(source), detail="No supported images discovered."))
    for key in sorted(images.keys() | labels.keys()):
        image_paths, label_paths = images[key], labels[key]
        stem = (image_paths or label_paths)[0].stem
        sample = Sample(stem, list(map(str, image_paths)), list(map(str, label_paths)))
        start = len(issues)
        for kind, paths in (("image", image_paths), ("label", label_paths)):
            if not paths:
                issues.append(Issue("error", f"missing_{kind}", stem, detail=f"No matching {kind} for stem."))
            elif len(paths) > 1:
                issues.append(Issue("error", f"duplicate_{kind}_stem", stem, detail="Ambiguous case-insensitive stem: " + "; ".join(map(str, paths))))
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    width, height = image.size
                    if min(width, height) < 10:
                        issues.append(Issue("error", "tiny_image", stem, str(path), detail="Ultralytics requires both image dimensions to be at least 10 px."))
                    if image.getexif().get(274, 1) != 1:
                        issues.append(Issue("warning", "exif_orientation", stem, str(path), detail="EXIF orientation is not identity; visually confirm polygon alignment. Plots use stored pixels."))
                if len(image_paths) == 1:
                    sample.width, sample.height = width, height
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                issues.append(Issue("error", "unreadable_image", stem, str(path), detail=str(exc)))
        for path in label_paths:
            polygons, status, label_issues, formats = parse_label(path, stem, coordinate_tolerance)
            issues.extend(label_issues)
            if len(label_paths) == 1:
                sample.polygons, sample.label_status, sample.formats = polygons, status, formats
        if len(label_paths) > 1:
            sample.label_status = "ambiguous"
        sample.eligible = len(image_paths) == len(label_paths) == 1 and not any(i.severity == "error" for i in issues[start:])
        samples.append(sample)
    formats = Counter()
    for sample in samples:
        formats.update(sample.formats)
    summary = {
        "source": str(source), "image_files": sum(map(len, images.values())),
        "label_files": sum(map(len, labels.values())), "stem_groups": len(samples),
        "matched_unambiguous_pairs": sum(len(s.images) == len(s.labels) == 1 for s in samples),
        "eligible_samples": sum(s.eligible for s in samples),
        "empty_labels": sum(s.label_status == "empty" for s in samples),
        "invalid_labels": sum(s.label_status == "invalid" for s in samples),
        "errors": sum(i.severity == "error" for i in issues),
        "warnings": sum(i.severity == "warning" for i in issues),
        "formats": dict(formats),
        "class_counts": class_counts(samples),
        "count_scope": "Valid polygon rows in unambiguous label files, including valid rows within otherwise invalid samples. Repeated rows retained.",
        "expected_names": CLASS_NAMES,
        "coordinate_tolerance": coordinate_tolerance,
        "metadata_status": "No metadata found; using the user-confirmed class mapping." if not metadata else "See metadata records and issues.",
    }
    return Dataset(str(source), samples, issues, metadata, summary)


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def instance_rows(dataset: Dataset):
    rows = []
    for sample in dataset.samples:
        if sample.width is None:
            continue
        for polygon in sample.polygons:
            x1, y1, x2, y2 = polygon.bounds
            width, height = (x2 - x1) * sample.width, (y2 - y1) * sample.height
            row = {"stem": sample.stem, "line": polygon.line, "class_id": polygon.class_id, "class_name": CLASS_NAMES[polygon.class_id],
                   "polygon_area_fraction": polygon.area, "polygon_area_px2": polygon.area * sample.width * sample.height,
                   "box_width_px": width, "box_height_px": height}
            for size in (640, 960):
                scale = size / max(sample.width, sample.height)
                row.update({f"box_width_{size}_px": width * scale, f"box_height_{size}_px": height * scale, f"box_short_side_{size}_px": min(width, height) * scale})
            rows.append(row)
    return rows


def ensure_separate_output(output: Path, source: Path):
    output, source = output.resolve(), source.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output directory must be separate from the source dataset (not inside or an ancestor).")


def export_tables(dataset: Dataset, output: str | Path):
    output = Path(output).resolve()
    ensure_separate_output(output, Path(dataset.source))
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(dataset.summary, indent=2), encoding="utf-8")
    issue_fields = ["severity", "code", "stem", "path", "line", "detail"]
    write_csv(output / "issues.csv", [asdict(i) for i in dataset.issues], issue_fields)
    rows = [{"stem": s.stem, "images": " | ".join(s.images), "labels": " | ".join(s.labels), "width_px": s.width,
             "height_px": s.height, "label_status": s.label_status, "valid_instances": len(s.polygons), "eligible": s.eligible} for s in dataset.samples]
    write_csv(output / "samples.csv", rows, ["stem", "images", "labels", "width_px", "height_px", "label_status", "valid_instances", "eligible"])
    write_csv(output / "class_counts.csv", dataset.summary["class_counts"], ["class_id", "class_name", "images", "instances"])
    instances = instance_rows(dataset)
    fields = ["stem", "line", "class_id", "class_name", "polygon_area_fraction", "polygon_area_px2", "box_width_px", "box_height_px"]
    fields += [f"box_{axis}_{size}_px" for size in (640, 960) for axis in ("width", "height", "short_side")]
    write_csv(output / "instances.csv", instances, fields)
    resolutions = Counter((s.width, s.height) for s in dataset.samples if s.width is not None)
    write_csv(output / "resolutions.csv", [{"width_px": w, "height_px": h, "images": n} for (w, h), n in sorted(resolutions.items())], ["width_px", "height_px", "images"])
    write_csv(output / "formats.csv", [{"format": k, "rows_or_empty_files": v} for k, v in sorted(dataset.summary["formats"].items())], ["format", "rows_or_empty_files"])
    return output
