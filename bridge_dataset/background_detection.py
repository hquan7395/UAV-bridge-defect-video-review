"""Measure the effect of adding training backgrounds to the deduplicated UAV split."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np
import yaml
from PIL import Image, ImageOps

from .balanced_detection import EPOCHS, SCHEDULE, SEED, TRAIN_SIZE, train_fixed_epoch_detector
from .deduplicated_detection import DATASET as EXPORT, STUDY as PRIOR_STUDY, VARIANTS, save_csv
from .segmentation_experiments import ROOT, RUNS, digest, write_json

ADDED = ROOT / "data" / "bridge_yolo_detect_balanced_bg"
STUDY = RUNS / "uav_dedup_background_ablation"
ARMS = {"control": EXPORT, "backgrounds": ADDED}
ERRORS = ("duplicate", "poor_fit", "wrong_class", "background")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def paths_for(dataset, name):
    return (dataset / name).read_text(encoding="utf-8").splitlines()


def fingerprint(path):
    with Image.open(path) as source:
        source.draft("L", (80, 80))
        small = np.asarray(ImageOps.exif_transpose(source).convert("L").resize((17, 16)))
    differences = (small[:, 1:] > small[:, :-1]).ravel()
    return int.from_bytes(np.packbits(differences).tobytes(), "big")


def rebuild_dataset():
    """Rebuild the supplied folder with the prior split and keep a recoverable copy."""
    prior = json.loads((EXPORT / "verification.json").read_text())
    supplied = json.loads((ADDED / "verification.json").read_text())
    if supplied.get("background_images", {}).get("derived_from") == EXPORT.name:
        return

    staging = ROOT / ".test-tmp" / "bridge_yolo_detect_balanced_bg_stage"
    backup = ROOT / "data" / "bridge_yolo_detect_balanced_bg_before_dedup"
    workspace = ROOT.resolve()
    for path in (ADDED, staging, backup):
        if not path.resolve().is_relative_to(workspace):
            raise ValueError(f"Path is outside the project: {path}")
    if backup.exists():
        raise FileExistsError(backup)
    rows = read_csv(EXPORT / "split_manifest.csv")
    negatives = read_csv(ADDED / "background_manifest.csv")
    source_rows = {r["stem"]: r for r in read_csv(ADDED / "split_manifest.csv")}
    assert len(rows) == 531 and len(negatives) == 44
    for row in rows:
        source = source_rows[row["stem"]]
        assert source["image_sha256"] == row["image_sha256"]
        assert int(source["polygons"]) == int(row["boxes"])
        assert (ADDED / source["label"]).read_bytes() == (EXPORT / row["label"]).read_bytes()
    rows.extend({
        "stem": r["stem"], "image_sha256": r["image_sha256"], "split": "train",
        "image": r["image"], "label": r["label"], "boxes": "0", "resampled_train_occurrences": "1",
    } for r in negatives)
    bg_stems = {r["stem"] for r in negatives}
    for row in rows:
        root = ADDED if row["stem"] in bg_stems else EXPORT
        for key in ("image", "label"):
            source = root / row[key]
            dest = staging / row[key]
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, dest)
            if key == "image" and digest(dest) != row["image_sha256"]:
                raise ValueError(f"Image does not match the recorded checksum: {source}")
            if key == "label" and row["stem"] in bg_stems and dest.read_bytes().strip():
                raise ValueError(f"Background label is not empty: {source}")

    for name in ("train.txt", "train_resampled.txt"):
        images = paths_for(EXPORT, name) + ["./" + row["image"] for row in negatives]
        (staging / name).write_text("\n".join(images) + "\n", encoding="utf-8")
    for name in ("test.txt", "train.yaml", "train_resampled.yaml", "removed_duplicates.csv"):
        copyfile(EXPORT / name, staging / name)
    copyfile(EXPORT / "test.yaml", staging / "data.yaml")
    copyfile(EXPORT / "test.yaml", staging / "test.yaml")
    copyfile(EXPORT / "train_resampled.yaml", staging / "training.yaml")
    copyfile(ADDED / "background_manifest.csv", staging / "background_manifest.csv")
    save_csv(staging / "split_manifest.csv", rows)
    write_json(staging / "verification.json", {
        **prior,
        "train_images": prior["train_images"] + len(negatives),
        "train_images_after_resampling": prior["train_images_after_resampling"] + len(negatives),
        "background_images": {
            "count": len(negatives), "derived_from": EXPORT.name, "resampled": False,
            "by_source": dict(Counter(r["source"] for r in negatives)),
        },
    })
    (staging / "README.md").write_text(
        "# Deduplicated UAV split with training backgrounds\n\n"
        "This dataset uses the previous duplicate-free split and adds 44 supplied backgrounds to training. "
        "The test set and original box annotations match the duplicate-free control. "
        "The resampled list adds the same repeats as the control and includes each background once.\n\n"
        "Negative-image provenance is recorded in background_manifest.csv.\n",
        encoding="utf-8",
    )
    ADDED.rename(backup)
    try:
        staging.rename(ADDED)
    except OSError:
        backup.rename(ADDED)
        raise
    print(f"Rebuilt {ADDED.name} from {EXPORT.name}; original folder saved at {backup.name}.", flush=True)


def check_dataset():
    rebuild_dataset()
    base = {r["stem"]: r for r in read_csv(EXPORT / "split_manifest.csv")}
    supplied = {r["stem"]: r for r in read_csv(ADDED / "split_manifest.csv")}
    backgrounds = {r["stem"]: r for r in read_csv(ADDED / "background_manifest.csv")}
    assert len(base) == 531 and len(supplied) == 575 and len(backgrounds) == 44
    assert set(supplied) - set(base) == set(backgrounds)
    assert all(supplied[stem] == row for stem, row in base.items())
    assert yaml.safe_load((ADDED / "data.yaml").read_text()) == yaml.safe_load((EXPORT / "test.yaml").read_text())
    assert paths_for(EXPORT, "test.txt") == paths_for(ADDED, "test.txt")
    for name in ("train.txt", "train_resampled.txt"):
        expected = Counter(paths_for(EXPORT, name))
        expected.update("./" + r["image"] for r in backgrounds.values())
        assert expected == Counter(paths_for(ADDED, name)), name

    def check_row(row):
        path = ADDED / row["image"]
        sha = digest(path)
        assert sha == row["image_sha256"], path
        label = (ADDED / row["label"]).read_bytes()
        if row["stem"] in backgrounds:
            assert not label.strip() and row["split"] == "train" and row["resampled_train_occurrences"] == "1"
            source = backgrounds[row["stem"]]
            assert sha == source["image_sha256"] and row["image"] == source["image"]
            with Image.open(path) as image:
                image.load()
                assert image.size == (int(source["width"]), int(source["height"]))
        else:
            assert sha == digest(EXPORT / row["image"]), path
            assert label == (EXPORT / row["label"]).read_bytes(), row["label"]
        return sha

    with ThreadPoolExecutor(max_workers=6) as pool:
        actual = dict(zip(supplied, pool.map(check_row, supplied.values()), strict=True))
        representatives = {row["image_sha256"]: row for row in base.values()}
        refs = list(representatives.values())
        hashes = list(pool.map(lambda r: fingerprint(ADDED / r["image"]), refs))
        bg_hashes = list(pool.map(lambda r: fingerprint(ADDED / r["image"]), backgrounds.values()))

    train = {actual[s] for s, r in supplied.items() if r["split"] == "train"}
    test = {actual[s] for s, r in supplied.items() if r["split"] == "test"}
    bg = {actual[s] for s in backgrounds}
    assert train.isdisjoint(test) and len(bg) == 44 and len(set(actual.values())) == len(supplied)
    assert bg.isdisjoint({r["image_sha256"] for r in base.values()})
    nearest = []
    for stem, value in zip(backgrounds, bg_hashes, strict=True):
        distance, row = min(
            (((value ^ pos).bit_count(), row) for pos, row in zip(hashes, refs, strict=True)),
            key=lambda pair: pair[0],
        )
        nearest.append({
            "background": stem, "nearest_uav_image": row["stem"], "nearest_uav_split": row["split"],
            "dhash_distance_of_256": distance,
        })
    assert len({h for h in bg_hashes}) == 44
    stats = {arm: json.loads((dataset / "verification.json").read_text()) for arm, dataset in ARMS.items()}
    assert stats["control"]["classes"] == stats["backgrounds"]["classes"]
    for arm, dataset in ARMS.items():
        for resampled in (False, True):
            source = dataset / ("train_resampled.txt" if resampled else "train.txt")
            config = STUDY / f"{arm}_{'resampled' if resampled else 'plain'}.yaml"
            config.parent.mkdir(parents=True, exist_ok=True)
            names = yaml.safe_load((dataset / "test.yaml").read_text())["names"]
            config.write_text(yaml.safe_dump({"train":str(source), "val":str(source), "names":names}), encoding="utf-8")
    checks = {
        "train_positive_images": sum(r["split"] == "train" for r in base.values()),
        "test_images": sum(r["split"] == "test" for r in base.values()),
        "test_boxes": sum(int(r["boxes"]) for r in base.values() if r["split"] == "test"),
        "removed_exact_uav_duplicates": stats["control"]["removed_exact_duplicates"],
        "total_exact_duplicates": len(supplied) - len(set(actual.values())),
        "unique_test_hashes": len(test),
        "train_and_test_exact_hash_overlap": len(train & test),
        "positive_training_and_test_files_match_control": True,
        "background_images": len(backgrounds), "sources": dict(Counter(r["source"] for r in backgrounds.values())),
        "empty_training_background_labels_verified": True, "background_oversampling_repeats": 0,
        "manifests": {arm: digest(d / "split_manifest.csv") for arm, d in ARMS.items()},
        "nearest_uav_dhash": sorted(nearest, key=lambda row: row["dhash_distance_of_256"]),
        "stats": stats,
    }
    write_json(STUDY / "dataset_checks.json", checks)
    print(json.dumps({k:v for k,v in checks.items() if k not in {"stats","nearest_uav_dhash"}}, indent=2), flush=True)
    print("Smallest background-to-UAV difference hashes:", checks["nearest_uav_dhash"][:5], flush=True)


def evaluate(checkpoint, folder, threshold, expected, *, save_json=False):
    import torch
    from torchvision.ops import nms
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import box_iou

    tally = Counter()
    by_class = {}
    seen = set()
    counts_by_score = {}

    class BackgroundValidator(DetectionValidator):
        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for si, (pred, matches) in enumerate(zip(preds, self.metrics.stats["tp"][-len(preds):], strict=True)):
                target = self._prepare_batch(si, batch)
                stem = Path(target["im_file"]).stem
                seen.add(stem)
                ious = box_iou(target["bboxes"], pred["bboxes"]).cpu().numpy()
                scores = pred["conf"].cpu().numpy()
                all_best_iou = ious.max(axis=0, initial=0)
                for score, tp, bg in zip(scores, matches[:, 0], all_best_iou < .10, strict=True):
                    counts = counts_by_score.setdefault(float(score), Counter())
                    counts.update(tp=int(tp), fp=int(not tp), background=int(bg))
                selected = scores >= .25
                labels = pred["cls"].cpu().numpy().astype(int)[selected]
                gt_cls = target["cls"].cpu().numpy()
                same = gt_cls[:, None] == labels
                matched = matches[selected, 0]
                same_iou = np.where(same, ious[:, selected], 0).max(axis=0, initial=0)
                any_iou = all_best_iou[selected]
                tally["tp"] += int(matched.sum())
                tally["fn"] += len(target["cls"]) - int(matched.sum())
                tally["fp"] += int((~matched).sum())
                for k in np.flatnonzero(~matched):
                    if same_iou[k] >= .50:
                        kind = "duplicate"
                    elif same_iou[k] >= .10:
                        kind = "poor_fit"
                    elif any_iou[k] >= .10:
                        kind = "wrong_class"
                    else:
                        kind = "background"
                    tally[kind] += 1
                    by_class.setdefault(self.names[labels[k]], Counter())[kind] += 1

    nms(torch.tensor([[0., 0., 1., 1.]], device="cuda"), torch.ones(1, device="cuda"), 0.7)
    torch.cuda.synchronize()
    metrics = YOLO(checkpoint).val(
        validator=BackgroundValidator, data=str(ADDED / "data.yaml"), split="test",
        imgsz=TRAIN_SIZE, batch=32, rect=True, device=0, workers=0, conf=0.001, iou=threshold,
        max_det=300, quantize=16, tile=False, agnostic_nms=False, plots=False, save_json=save_json,
        project=str(folder), name=f"test_nms_{threshold:.2f}", exist_ok=True,
    )
    assert len(seen) == expected["test_images"]
    assert tally["tp"] + tally["fn"] == expected["test_boxes"]
    assert sum(tally[k] for k in ERRORS) == tally["fp"]
    class_rows = [
        {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
        for row in metrics.summary(decimals=8)
    ]
    assert {r["Class"]: r["Instances"] for r in class_rows} == {
        c["name"]: c["test"] for c in expected["stats"]["control"]["classes"]
    }
    counts = {key: tally[key] for key in ("tp", "fp", "fn", *ERRORS)}
    counts["precision"] = tally["tp"] / max(1, tally["tp"] + tally["fp"])
    counts["recall"] = tally["tp"] / expected["test_boxes"]
    counts["f1"] = 2 * tally["tp"] / (2 * tally["tp"] + tally["fp"] + tally["fn"])
    cumulative = Counter()
    operating_points = []
    for score, row in sorted(counts_by_score.items(), reverse=True):
        cumulative.update(row)
        if score >= .25 or row["tp"]:
            operating_points.append({"confidence": score, **dict(cumulative)})
    box = metrics.box
    summary = {
        "map50": float(box.map50), "map75": float(box.map75), "map50_95": float(box.map),
        "precision": float(box.mp), "recall": float(box.mr), "f1": float(box.f1.mean()),
        "fixed_25": counts, "unmatched_by_predicted_class": by_class, "per_class": class_rows,
        "operating_points": operating_points,
    }
    if save_json:
        path = folder / f"test_nms_{threshold:.2f}" / "predictions.json"
        predictions = json.loads(path.read_text())
        assert {p["image_id"] for p in predictions} <= seen
        assert all(1 <= p["category_id"] <= len(class_rows) for p in predictions)
        summary["prediction_json"] = str(path.relative_to(ROOT))
        summary["prediction_json_sha256"] = digest(path)
    return summary


def run_variant(arm, name, *, seed=SEED, save_json=False):
    checks = json.loads((STUDY / "dataset_checks.json").read_text())
    assert digest(ARMS[arm] / "split_manifest.csv") == checks["manifests"][arm]
    title, weighted, resampled = VARIANTS[name]
    destination = STUDY if seed == SEED else STUDY / "repeat_seeds" / f"seed_{seed}"
    folder = destination / arm / name
    reused = seed == SEED and arm == "control"
    checkpoint = (PRIOR_STUDY / name if reused else folder) / "weights" / "last.pt"
    if reused:
        previous = json.loads((PRIOR_STUDY / name / "test_metrics.json").read_text())
        assert digest(checkpoint) == previous["checkpoint_sha256"]
        assert previous["split_manifest_sha256"] == checks["manifests"]["control"]
    elif not checkpoint.exists():
        # The release includes prediction exports inside the seed-45 run folders.
        if any((folder / path).exists() for path in ("args.yaml", "results.csv", "weights")):
            raise RuntimeError(f"Incomplete training run in {folder}.")
        config = STUDY / f"{arm}_{'resampled' if resampled else 'plain'}.yaml"
        checkpoint = train_fixed_epoch_detector(
            checks["stats"][arm], config, destination / arm, name, weighted=weighted, resampled=resampled, seed=seed,
            exist_ok=folder.is_dir(),
        )
    log = read_csv(checkpoint.parents[1] / "results.csv")
    assert checkpoint.name == "last.pt" and int(log[-1]["epoch"]) == EPOCHS
    results = {f"{t:.2f}": evaluate(checkpoint, folder, t, checks, save_json=save_json) for t in (0.70, 0.60)}
    if reused:
        assert abs(results["0.70"]["map50_95"] - previous["map50_95"]) < .0003
    write_json(folder / "test_metrics.json", {
        "variant": title, "arm": arm, "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": digest(checkpoint), "training_epochs": EPOCHS, "reused_checkpoint": reused, "seed": seed,
        "manifest_sha256": checks["manifests"][arm],
        "training_entries": checks["stats"][arm]["train_images_after_resampling" if resampled else "train_images"],
        "results": results,
    })
    result = results["0.70"]
    print(f"{arm} / {name} | mAP50–95 {result['map50_95']:.2%} | "
          f"background predictions {result['fixed_25']['background']}", flush=True)


def report():
    checks = json.loads((STUDY / "dataset_checks.json").read_text())
    models = {
        arm: {name: json.loads((STUDY / arm / name / "test_metrics.json").read_text()) for name in VARIANTS}
        for arm in ARMS
    }
    for runs in models.values():
        for run in runs.values():
            assert digest(ROOT / run["checkpoint"]) == run["checkpoint_sha256"]
    lines = [
        "# Effect of 44 background training images",
        "",
        "Each pair uses the same 425 positive training images, the same annotations, and the same 106 test images with 577 boxes. "
        "The background runs add 44 verified empty-label images to training. All 575 images in the augmented dataset have distinct SHA-256 hashes.",
        "All runs use COCO-pretrained YOLO11n, whole images at 1280, seed 42, and the epoch-78 last checkpoint on the 80-epoch schedule. "
        "The four controls are the existing checkpoints trained on the prior deduplicated split.",
        "With the epoch count fixed, adding 44 images also adds batches per epoch. The test set contains annotated positive UAV images. "
        "Background counts describe predictions with less than 10% IoU to every annotation.",
        "",
    ]
    for threshold in ("0.70", "0.60"):
        lines.extend([
            f"## NMS IoU {float(threshold):.0%}",
            "",
            "| Variant | mAP50–95 control → +44 | Change | mAP50 control → +44 | Matched boxes control → +44 | Unmatched control → +44 | Background control → +44 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, (title, _, _) in VARIANTS.items():
            a, b = (models[arm][name]["results"][threshold] for arm in ARMS)
            p, q = a["fixed_25"], b["fixed_25"]
            lines.append(f"| {title} | {a['map50_95']:.2%} → {b['map50_95']:.2%} | "
                         f"{100*(b['map50_95']-a['map50_95']):+.2f} pp | "
                         f"{a['map50']:.2%} → {b['map50']:.2%} | {p['tp']} → {q['tp']} | "
                         f"{p['fp']} → {q['fp']} | {p['background']} → {q['background']} |")
        lines.extend(["", "Counts use confidence at least 25% and match IoU at least 50%.", ""])
    lines.extend([
        "## Background errors at comparable recall",
        "",
        "At 60% NMS, the background run uses the highest confidence that reaches at least the control’s number of matches at 25%. "
        "This test-set diagnostic shows how much of the change persists when the match count is held comparable.",
        "",
        "| Variant | Matches control → +44 | Background errors control → +44 | Confidence with +44 |",
        "|---|---:|---:|---:|",
    ])
    for name, (title, _, _) in VARIANTS.items():
        a,b = (models[arm][name]["results"]["0.60"] for arm in ARMS)
        p = a["fixed_25"]
        q = next((row for row in b["operating_points"] if row["tp"] >= p["tp"]), None)
        if q is not None:
            lines.append(
                f"| {title} | {p['tp']} → {q['tp']} | {p['background']} → {q['background']} | {q['confidence']:.2%} |"
            )
    lines.append("")
    lines.extend([
        "## Class AP50–95 at 70% NMS", "",
        "| Class | Test boxes | Neither | Weighting only | Resampling only | Both |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i, c in enumerate(checks["stats"]["control"]["classes"]):
        values = []
        for name in VARIANTS:
            a,b = (models[arm][name]["results"]["0.70"]["per_class"][i]["mAP50-95"] for arm in ARMS)
            values.append(f"{a:.2%} → {b:.2%}")
        lines.append("| " + " | ".join([c["name"],str(c["test"]),*values]) + " |")
    write_json(STUDY / "metrics.json", {
        "dataset_checks": checks, "training": {"size":TRAIN_SIZE,"epochs":EPOCHS,"schedule":SCHEDULE,"seed":SEED},
        "evaluation": {"size":TRAIN_SIZE,"batch":32,"nms":[.70,.60],"confidence_floor":.001,
                       "fixed_threshold":.25,"match_iou":.50,"background_iou_upper_bound":.10},
        "models": models,
    })
    (STUDY / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "run", "report"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("variant", nargs="?", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()
    if args.phase == "check":
        check_dataset()
    elif args.phase == "report":
        report()
    elif args.arm and args.variant:
        run_variant(args.arm, args.variant, seed=args.seed, save_json=args.save_json)
    else:
        parser.error("run requires an arm and a variant")


if __name__ == "__main__":
    main()
