"""Compare box-count weighting and resampling on a duplicate-free UAV split."""

import argparse
import csv
import json
from collections import defaultdict
from shutil import copyfile

import numpy as np
import yaml
from PIL import Image

from .balanced_detection import (
    CLASS_POWER,
    EPOCHS,
    SCHEDULE,
    SEED,
    TEST_FRACTION,
    TRAIN_SIZE,
    rare_repeats,
    select_test_groups,
    train_fixed_epoch_detector,
)
from .segmentation_experiments import BOX_DATA, ROOT, RUNS, digest, write_json

DATASET = ROOT / "data" / "bridge_yolo_detect_dedup"
STUDY = RUNS / "uav_dedup_1280_ablation"
VARIANTS = {
    "unweighted": ("Neither", False, False),
    "weighted": ("Class weighting only", True, False),
    "resampled": ("Resampling only", False, True),
    "weighted_resampled": ("Weighting and resampling", True, True),
}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def labels_for(row):
    return (BOX_DATA / row["label"]).read_text(encoding="utf-8").splitlines()


def prepare():
    source_manifest = BOX_DATA / "split_manifest.csv"
    with source_manifest.open(newline="", encoding="utf-8") as handle:
        original = list(csv.DictReader(handle))
    names = yaml.safe_load((BOX_DATA / "data.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names)
    groups = defaultdict(list)
    for row in original:
        groups[row["image_sha256"]].append(row)
    rows, duplicate_log = [], []
    for sha, group in groups.items():
        representative = min(group, key=lambda r: (-int(r["boxes"]), r["stem"]))
        rows.append(representative)
        retained_labels = sorted(labels_for(representative))
        for other in group:
            if other is representative:
                continue
            duplicate_log.append({
                "image_sha256": sha, "retained": representative["stem"],
                "excluded": other["stem"], "retained_box_count": representative["boxes"],
                "excluded_box_count": other["boxes"],
                "annotations_match": sorted(labels_for(other)) == retained_labels,
            })
    rows.sort(key=lambda r: r["stem"])

    areas = []
    for row in rows:
        with Image.open(BOX_DATA / row["image"]) as image:
            w, h = image.size
        scale = w * h * (TRAIN_SIZE / max(w, h)) ** 2
        labels = [list(map(float, line.split())) for line in labels_for(row)]
        if len(labels) != int(row["boxes"]):
            raise ValueError(f"Unexpected box count for {row['stem']}.")
        areas.append([(int(cls), bw * bh * scale) for cls, _, _, bw, bh in labels])
    cutoffs = [
        np.quantile([area for image in areas for cls, area in image if cls == c], [1 / 3, 2 / 3])
        for c in range(nc)
    ]
    features = np.zeros((len(rows), nc * 4 + 1), dtype=int)
    features[:, -1] = 1
    for i, boxes in enumerate(areas):
        for cls, area in boxes:
            size = np.searchsorted(cutoffs[cls], area, side="right")
            features[i, cls] += 1
            features[i, nc + cls * 3 + size] += 1
    test = select_test_groups(features)
    train = ~test
    raw_counts = features[train, :nc].sum(axis=0)
    repeats, rare = rare_repeats(features, [[i] for i in range(len(rows))], train, raw_counts)
    occurrences = np.asarray([1 + repeats.get(i, 0) if train[i] else 0 for i in range(len(rows))])
    resampled_counts = occurrences @ features[:, :nc]
    weights = raw_counts.astype(float) ** -CLASS_POWER
    weights /= weights.mean()

    DATASET.mkdir(exist_ok=True)
    marker = DATASET / "INCOMPLETE.txt"
    marker.touch()
    manifest = []
    lists = {"train": [], "train_resampled": [], "test": []}
    for i, row in enumerate(rows):
        split = "test" if test[i] else "train"
        outputs = {}
        for key, folder in (("image", "images"), ("label", "labels")):
            source = BOX_DATA / row[key]
            target = DATASET / folder / split / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
            if key == "image" and digest(target) != row["image_sha256"]:
                raise ValueError(f"Source image changed for {row['stem']}.")
            outputs[key] = target.relative_to(DATASET).as_posix()
        path = "./" + outputs["image"]
        lists[split].append(path)
        lists["train_resampled"].extend([path] * occurrences[i])
        manifest.append({
            "stem": row["stem"], "image_sha256": row["image_sha256"], "split": split,
            **outputs, "boxes": int(row["boxes"]), "resampled_train_occurrences": int(occurrences[i]),
        })
    for name, paths in lists.items():
        (DATASET / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    for filename, paths in {
        "train.yaml": dict(train="train.txt", val="train.txt"),
        "train_resampled.yaml": dict(train="train_resampled.txt", val="train_resampled.txt"),
        "test.yaml": dict(train="train.txt", val="test.txt", test="test.txt"),
    }.items():
        (DATASET / filename).write_text(yaml.safe_dump({**paths, "names": names}, sort_keys=False), encoding="utf-8")
    save_csv(DATASET / "split_manifest.csv", manifest)
    if duplicate_log:
        save_csv(DATASET / "removed_duplicates.csv", duplicate_log)
    train_hashes = {r["image_sha256"] for r in manifest if r["split"] == "train"}
    test_hashes = {r["image_sha256"] for r in manifest if r["split"] == "test"}
    assert train_hashes.isdisjoint(test_hashes)
    assert len(train_hashes) + len(test_hashes) == len(manifest) == len(groups)

    totals = features.sum(axis=0)
    test_counts = features[test].sum(axis=0)
    stats = {
        "source_manifest_sha256": digest(source_manifest), "source_images": len(original),
        "removed_exact_duplicates": len(duplicate_log),
        "removed_copies_with_different_annotations": sum(not r["annotations_match"] for r in duplicate_log),
        "duplicate_representative": "Most annotated boxes, then lowest image ID",
        "train_images": len(train_hashes), "test_images": len(test_hashes),
        "train_images_after_resampling": len(lists["train_resampled"]),
        "test_target_fraction": TEST_FRACTION, "class_weight_exponent": CLASS_POWER,
        "size_measure": f"Box area in square pixels at whole-image size {TRAIN_SIZE}",
        "classes": [
            {"id": c, "name": names[c], "total": int(totals[c]), "train": int(raw_counts[c]),
             "test_target": int(np.floor(totals[c] * TEST_FRACTION + 0.5)),
             "test": int(test_counts[c]), "test_by_size": test_counts[nc+c*3:nc+c*3+3].tolist(),
             "resampled_class": c in rare, "train_after_resampling": int(resampled_counts[c]),
             "class_weight": float(weights[c])}
            for c in range(nc)
        ],
    }
    write_json(DATASET / "verification.json", stats)
    marker.unlink()
    print(json.dumps(stats, indent=2), flush=True)


def read_stats():
    if (DATASET / "INCOMPLETE.txt").exists():
        raise RuntimeError("The duplicate-free split export is incomplete.")
    return json.loads((DATASET / "verification.json").read_text(encoding="utf-8"))


def run_variant(name):
    from ultralytics import YOLO, __version__

    stats = read_stats()
    title, weighted, resampled = VARIANTS[name]
    folder = STUDY / name
    checkpoint = folder / "weights" / "last.pt"
    if folder.exists():
        with (folder / "results.csv").open(newline="", encoding="utf-8") as handle:
            completed = int(list(csv.DictReader(handle))[-1]["epoch"])
        if not checkpoint.is_file() or completed != EPOCHS:
            raise RuntimeError(f"Incomplete training run in {folder}.")
    else:
        training_yaml = "train_resampled.yaml" if resampled else "train.yaml"
        checkpoint = train_fixed_epoch_detector(
            stats, DATASET / training_yaml, STUDY, name, weighted=weighted, resampled=resampled,
        )
    assert checkpoint.name == "last.pt"

    result = YOLO(checkpoint).val(
        data=str(DATASET / "test.yaml"), split="test", imgsz=TRAIN_SIZE, batch=32, workers=0,
        device=0, conf=0.001, iou=0.7, max_det=300, quantize=16, tile=False,
        project=str(STUDY / "evaluation"), name=name, exist_ok=True, plots=False,
    )
    metrics = result.box
    rows = [
        {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
        for row in result.summary(decimals=8)
    ]
    assert {r["Class"]: r["Instances"] for r in rows} == {c["name"]: c["test"] for c in stats["classes"]}
    summary = {
        "variant": title, "weighted": weighted, "resampled": resampled,
        "ultralytics": __version__,
        "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest(checkpoint),
        "split_manifest_sha256": digest(DATASET / "split_manifest.csv"),
        "training_samples": stats["train_images_after_resampling" if resampled else "train_images"],
        "test_images": stats["test_images"], "test_boxes": sum(c["test"] for c in stats["classes"]),
        "map50": float(metrics.map50), "map75": float(metrics.map75), "map50_95": float(metrics.map),
        "precision": float(metrics.mp), "recall": float(metrics.mr), "f1": float(metrics.f1.mean()),
        "per_class": rows,
    }
    write_json(folder / "test_metrics.json", summary)
    print(f"{title}: {summary['map50_95']:.2%} mAP50–95", flush=True)


def report():
    stats = read_stats()
    manifest_hash = digest(DATASET / "split_manifest.csv")
    models = {name: json.loads((STUDY / name / "test_metrics.json").read_text()) for name in VARIANTS}
    assert all(run["split_manifest_sha256"] == manifest_hash for run in models.values())
    for run in models.values():
        checkpoint = ROOT / run["checkpoint"]
        assert checkpoint.name == "last.pt" and digest(checkpoint) == run["checkpoint_sha256"]
    write_json(STUDY / "metrics.json", {
        "split": stats, "split_manifest_sha256": manifest_hash,
        "training": {"size": TRAIN_SIZE, "epochs": EPOCHS, "scheduled_epochs": SCHEDULE,
                     "seed": SEED, "batch": 16, "validation": False, "checkpoint_selection": "last.pt"},
        "evaluation": {"size": TRAIN_SIZE, "batch": 32, "confidence_floor": 0.001,
                       "nms_iou": 0.7, "max_det": 300, "fp16": True, "tile": False},
        "models": models,
    })
    lines = [
        "# Duplicate-free UAV box detector experiment",
        "",
        f"Removed {stats['removed_exact_duplicates']} exact file duplicates before splitting. "
        f"The resulting split has {stats['train_images']} training images and {stats['test_images']} test images.",
        f"Duplicate groups retain the image with the most annotated boxes, with image ID breaking ties. "
        f"{stats['removed_copies_with_different_annotations']} removed copies had different box labels.",
        "",
        f"All runs started from COCO-pretrained YOLO11n, trained on whole images at 1280 and evaluated at 1280. "
        f"Each evaluation used last.pt at the fixed {EPOCHS}-epoch cutoff on the {SCHEDULE}-epoch schedule. "
        "The test set was excluded from training and checkpoint selection.",
        "Weights are based on the inverse square root of the original training box counts, normalized to mean one. "
        "Resampled runs repeat training images to increase rare-class box exposure. Extra samples increase training batches per epoch.",
        "",
        "## Held-out test results",
        "",
        "| Training variant | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in models.values():
        values = " | ".join(f"{run[k]:.2%}" for k in ("map50", "map75", "map50_95", "precision", "recall", "f1"))
        lines.append(f"| {run['variant']} | {values} |")
    lines.extend([
        "", "Precision, recall, and F1 are macro averages at Ultralytics’ confidence selected by smoothed F1.",
        "", "## Class distribution and AP50–95", "",
        "| Class | Unique-data boxes | Test target | Test boxes | Train boxes | Boxes per resampled epoch | Neither | Weighting | Resampling | Both |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ap = [{r["Class"]: r["mAP50-95"] for r in run["per_class"]} for run in models.values()]
    for cls in stats["classes"]:
        name = cls["name"]
        values = " | ".join(f"{run[name]:.2%}" for run in ap)
        lines.append(
            f"| {name} | {cls['total']} | {cls['test_target']} | {cls['test']} | {cls['train']} | "
            f"{cls['train_after_resampling']} | {values} |"
        )
    lines.extend(["", "All comparisons use a single seed and the same exact-duplicate-free split."])
    (STUDY / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "report"))
    parser.add_argument("variant", nargs="?", choices=VARIANTS)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "report":
        report()
    elif args.variant:
        run_variant(args.variant)
    else:
        parser.error("run requires a variant")


if __name__ == "__main__":
    main()
