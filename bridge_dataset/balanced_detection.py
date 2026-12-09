"""Train a box detector using a polygon-balanced holdout and rare-class repeats."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import yaml
from PIL import Image

from .segmentation_experiments import BOX_DATA, DATA, ROOT, RUNS, digest, write_json

EXPORT = ROOT / "data" / "bridge_yolo_detect_balanced"
RUN = RUNS / "uav_yolo11n_balanced_1280_weighted_resampled"
REPORT = RUNS / "uav_balanced_detection_results.json"
SEED = 42
TEST_FRACTION = 0.2
TRAIN_SIZE = 1280
TEST_SIZE = 960
EPOCHS = 78
SCHEDULE = 80
CLASS_POWER = 0.5


def polygon_areas(row):
    # Measure the annotated polygon in square pixels at the full-image evaluation scale.
    with Image.open(BOX_DATA / row["image"]) as image:
        width, height = image.size
    area_scale = width * height * (TEST_SIZE / max(width, height)) ** 2
    areas = []
    for label in (DATA / row["label"]).read_text(encoding="utf-8").splitlines():
        cls, *coords = label.split()
        xy = np.asarray(coords, dtype=float).reshape(-1, 2).clip(0, 1)
        x, y = xy.T
        area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
        areas.append((int(cls), area * area_scale))
    if len(areas) != int(row["boxes"]):
        raise ValueError(f"Polygon and box counts differ for {row['stem']}")
    return areas


def select_test_groups(group_features):
    """Minimize the scaled squared deviations for class, size, and image totals."""
    target = group_features.sum(axis=0) * TEST_FRACTION
    scale = np.sqrt(np.maximum(target, 1))
    # Keep instance balance the main objective, and use image count as a secondary term.
    scale[-1] *= 2
    target /= scale
    features = group_features / scale
    gram = features @ features.T
    squared = np.diag(gram)
    rng = np.random.default_rng(SEED)
    best_score = np.inf
    best = None
    for _ in range(24):
        selected = rng.random(len(features)) < TEST_FRACTION
        error = features[selected].sum(axis=0) - target
        while True:
            change = squared + 2 * (features @ error) * np.where(selected, -1, 1)
            one = int(change.argmin())
            if change[one] < -1e-9:
                error += features[one] * (-1 if selected[one] else 1)
                selected[one] = not selected[one]
                continue
            inside, outside = np.flatnonzero(selected), np.flatnonzero(~selected)
            swaps = change[inside, None] + change[outside] - 2 * gram[np.ix_(inside, outside)]
            a, b = np.unravel_index(swaps.argmin(), swaps.shape)
            if swaps[a, b] >= -1e-9:
                break
            i, j = inside[a], outside[b]
            selected[i], selected[j] = False, True
            error += features[j] - features[i]
        score = error @ error
        if score < best_score:
            best, best_score = selected.copy(), score
    return best


def rare_repeats(features, groups, train, class_counts):
    """Add up to two repeats per image hash to target 50% more rare-class polygons."""
    rare = np.flatnonzero(class_counts < 100)
    gain_target = 0.5 * class_counts[rare]
    majority = np.setdiff1d(np.arange(len(class_counts)), rare)
    counts = features[:, : len(class_counts)]
    # For a repeated hash, select the training annotation with the most rare instances.
    source_ids = [
        max(group, key=lambda i: counts[i, rare].sum()) for group in groups if train[group[0]]
    ]
    candidates = counts[source_ids]
    gains = candidates[:, rare]
    spillover = candidates[:, majority].sum(axis=1) * 0.025
    repetitions = np.zeros(len(source_ids), dtype=int)
    remaining = gain_target.copy()
    while True:
        residual = remaining - gains
        improvement = ((remaining**2 - residual**2) / gain_target).sum(axis=1) - spillover
        improvement[repetitions == 2] = -np.inf
        choice = int(improvement.argmax())
        if improvement[choice] <= 0:
            break
        repetitions[choice] += 1
        remaining -= gains[choice]
    return dict(zip(source_ids, repetitions.tolist())), rare.tolist()


def prepare():
    from collections import defaultdict

    with (BOX_DATA / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = yaml.safe_load((BOX_DATA / "data.yaml").read_text())["names"]
    nc = len(names)
    areas = [polygon_areas(row) for row in rows]
    cuts = [
        np.quantile([area for image in areas for cls, area in image if cls == c], [1 / 3, 2 / 3])
        for c in range(nc)
    ]
    features = np.zeros((len(rows), nc * 4 + 1), dtype=int)
    features[:, -1] = 1
    by_hash = defaultdict(list)
    for i, (row, labels) in enumerate(zip(rows, areas, strict=True)):
        by_hash[row["image_sha256"]].append(i)
        for cls, area in labels:
            size = np.searchsorted(cuts[cls], area, side="right")
            features[i, cls] += 1
            features[i, nc + cls * 3 + size] += 1
    groups = list(by_hash.values())
    choices = select_test_groups(np.stack([features[group].sum(axis=0) for group in groups]))
    test = np.zeros(len(rows), dtype=bool)
    for group, chosen in zip(groups, choices, strict=True):
        test[group] = chosen
    train = ~test
    actual_train = features[train].sum(axis=0)[:nc]
    repeats, rare = rare_repeats(features, groups, train, actual_train)
    occurrences = np.array([1 + repeats.get(i, 0) if train[i] else 0 for i in range(len(rows))])
    weighted_train = occurrences @ features[:, :nc]
    weights = actual_train.astype(float) ** -CLASS_POWER
    weights /= weights.mean()

    EXPORT.mkdir(exist_ok=True)
    marker = EXPORT / "INCOMPLETE.txt"
    marker.touch()
    manifest = []
    lists = {"train": [], "train_resampled": [], "test": []}
    for i, row in enumerate(rows):
        split = "test" if test[i] else "train"
        mapping = {}
        for key, folder in (("image", "images"), ("label", "labels")):
            source = BOX_DATA / row[key]
            dest = EXPORT / folder / split / source.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, dest)
            if key == "image" and digest(dest) != row["image_sha256"]:
                raise ValueError(f"Image hash changed for {row['stem']}")
            mapping[key] = dest.relative_to(EXPORT).as_posix()
        path = "./" + mapping["image"]
        lists[split].append(path)
        if train[i]:
            lists["train_resampled"].extend([path] * occurrences[i])
        manifest.append({
            "stem": row["stem"], "source_split": row["split"], "split": split, **mapping,
            "image_sha256": row["image_sha256"], "polygons": row["boxes"], "train_occurrences": int(occurrences[i]),
        })
    for name, items in lists.items():
        (EXPORT / f"{name}.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    with (EXPORT / "split_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    for filename, paths in {
        "training.yaml": dict(train="train_resampled.txt", val="train_resampled.txt"),
        "data.yaml": dict(train="train.txt", val="test.txt", test="test.txt"),
    }.items():
        (EXPORT / filename).write_text(yaml.safe_dump({**paths, "names": names}, sort_keys=False), encoding="utf-8")

    totals = features.sum(axis=0)
    heldout = features[test].sum(axis=0)
    stats = {
        "test_target_fraction": TEST_FRACTION, "group_key": "exact image SHA-256",
        "size_measure": f"Polygon area in square pixels at whole-image size {TEST_SIZE}",
        "train_images": int(train.sum()), "test_images": int(test.sum()),
        "train_unique_hashes": int((~choices).sum()), "test_unique_hashes": int(choices.sum()),
        "train_images_after_resampling": len(lists["train_resampled"]),
        "class_weight_exponent": CLASS_POWER,
        "classes": [
            {
                "id": c, "name": names[c], "total": int(totals[c]), "train": int(actual_train[c]),
                "test_target": int(np.floor(totals[c] * TEST_FRACTION + 0.5)), "test": int(heldout[c]),
                "total_by_size": totals[nc + c * 3:nc + c * 3 + 3].tolist(),
                "test_by_size": heldout[nc + c * 3:nc + c * 3 + 3].tolist(),
                "size_cutoffs_px2": cuts[c].tolist(),
                "resampled_class": c in rare, "train_after_resampling": int(weighted_train[c]),
                "class_weight": float(weights[c]),
            }
            for c in range(nc)
        ],
    }
    write_json(EXPORT / "verification.json", stats)
    marker.unlink()
    print(json.dumps(stats, indent=2), flush=True)


def train_fixed_epoch_detector(stats, training_yaml, project, name, *, weighted, resampled, seed=SEED,
                               exist_ok=False):
    """Train at the scheduled settings and return the final fixed-epoch checkpoint."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    classes = stats["classes"]
    counts = np.asarray([c["train"] for c in classes], dtype=np.float32)
    sample_counts = np.asarray([c["train_after_resampling" if resampled else "train"] for c in classes])
    n_samples = stats["train_images_after_resampling" if resampled else "train_images"]

    class FixedEpochTrainer(DetectionTrainer):
        def get_class_counts(self):
            return counts

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                return self.train_loader  # Ultralytics expects a loader for its bookkeeping.
            return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

        def validate(self):
            return {}, None

        def final_eval(self):
            strip_optimizer(self.last)

    def check_training_data(trainer):
        labels = trainer.train_loader.dataset.labels
        actual = np.bincount(
            np.concatenate([label["cls"].ravel() for label in labels]).astype(int), minlength=len(classes)
        )
        np.testing.assert_array_equal(actual, sample_counts)
        if weighted:
            np.testing.assert_allclose(
                trainer.model.class_weights.detach().cpu().numpy(),
                [c["class_weight"] for c in classes], rtol=1e-5,
            )
        assert len(labels) == n_samples
        trainer.metrics = {}
        trainer.best_fitness = -1.0
        print(f"Verified {len(labels)} training samples and class counts (weighted={weighted}).", flush=True)

    def stop_at_locked_epoch(trainer):
        if trainer.epoch + 1 >= EPOCHS:
            trainer.stop = True

    trainer = FixedEpochTrainer(overrides=dict(
        model=str(ROOT / "yolo11n.pt"), data=str(training_yaml),
        project=str(project), name=name, exist_ok=exist_ok, epochs=SCHEDULE, patience=0, val=False,
        imgsz=TRAIN_SIZE, batch=16, workers=4, cache="ram", seed=seed, device=0,
        cls_pw=CLASS_POWER if weighted else 0.0, save=True, plots=False,
    ))
    trainer.add_callback("on_train_start", check_training_data)
    trainer.add_callback("on_fit_epoch_end", stop_at_locked_epoch)
    trainer.train()
    with trainer.csv.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    completed = int(records[-1]["epoch"])
    if completed != EPOCHS:
        raise RuntimeError(f"Expected {EPOCHS} completed epochs, got {completed}.")
    return trainer.last


def train_and_test():
    import ultralytics
    from ultralytics import YOLO

    if (EXPORT / "INCOMPLETE.txt").exists():
        raise RuntimeError("The split export is incomplete.")
    stats = json.loads((EXPORT / "verification.json").read_text())
    classes = stats["classes"]
    checkpoint = train_fixed_epoch_detector(
        stats, EXPORT / "training.yaml", RUNS, RUN.name, weighted=True, resampled=True,
    )

    metrics = YOLO(checkpoint).val(
        data=str(EXPORT / "data.yaml"), split="test", imgsz=TEST_SIZE, batch=32,
        workers=0, device=0, conf=0.001, iou=0.7, max_det=300, quantize=16,
        project=str(RUNS), name=RUN.name + "_test", plots=True,
    )
    per_class = [
        {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
        for row in metrics.summary(decimals=6)
    ]
    by_name = {row["Class"]: row["Instances"] for row in per_class}
    assert by_name == {c["name"]: c["test"] for c in classes}
    result = {
        "model": "COCO-pretrained YOLO11n", "ultralytics_version": ultralytics.__version__,
        "split": stats, "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest(checkpoint),
        "training": {"size": TRAIN_SIZE, "epochs": EPOCHS, "schedule_epochs": SCHEDULE,
                     "seed": SEED, "batch": 16, "validation_used": False},
        "test": {"size": TEST_SIZE, "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                 "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
                 "per_class": per_class},
    }
    write_json(REPORT, result)
    print(json.dumps(result["test"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "all"))
    phase = parser.parse_args().phase
    if phase in {"prepare", "all"}:
        prepare()
    if phase in {"run", "all"}:
        train_and_test()


if __name__ == "__main__":
    main()
