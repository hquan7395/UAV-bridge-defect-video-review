"""Summarize matched training seeds and bootstrap the final seed's COCO predictions."""

import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from PIL import Image

from .background_detection import ADDED, ARMS, STUDY, VARIANTS, read_csv
from .balanced_detection import EPOCHS, SEED, TRAIN_SIZE
from .segmentation_experiments import ROOT, RUNS, digest, write_json

SEEDS = (SEED, 43, 44, 45)
OUT = STUDY / "repeat_seeds"
LAST_SEED = SEEDS[-1]
NMS = ("0.70", "0.60")
CONFIDENT = 0.50
BOOTS = 10_000
T_CRITICAL = 3.182446305  # two-sided 95% Student t, 3 degrees of freedom
SCRIPTS = RUNS / "uav_yolo11n_balanced_1280_weighted_resampled" / "error_analysis"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def t_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) != len(SEEDS):
        raise ValueError(f"Expected {len(SEEDS)} paired seed values.")
    mean = float(values.mean())
    radius = float(T_CRITICAL * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - radius, mean + radius], "by_seed": values.tolist()}


def load_runs():
    checks = read_json(STUDY / "dataset_checks.json")
    for arm, dataset in ARMS.items():
        assert digest(dataset / "split_manifest.csv") == checks["manifests"][arm]
    runs = {}
    comparable_args = {}
    for seed in SEEDS:
        folder = STUDY if seed == SEED else OUT / f"seed_{seed}"
        runs[seed] = {
            arm: {variant: read_json(folder / arm / variant / "test_metrics.json") for variant in VARIANTS}
            for arm in ARMS
        }
        for arm, conditions in runs[seed].items():
            for variant, result in conditions.items():
                assert result.get("seed", SEED) == seed and result["training_epochs"] == EPOCHS
                assert result.get("manifest_sha256", checks["manifests"][arm]) == checks["manifests"][arm]
                path = ROOT / result["checkpoint"]
                assert path.name == "last.pt" and digest(path) == result["checkpoint_sha256"]
                args = yaml.safe_load((path.parents[1] / "args.yaml").read_text())
                assert args["seed"] == seed
                for key in ("data", "project", "name", "save_dir", "seed", "exist_ok"):
                    args.pop(key, None)
                initial = comparable_args.setdefault((arm, variant), args)
                assert initial == args, (seed, arm, variant)
    return runs


def confident_background(metrics):
    candidates = [point for point in metrics["operating_points"] if point["confidence"] >= CONFIDENT]
    return candidates[-1]["background"] if candidates else 0


def summarize_training(runs):
    summary = {}
    for nms in NMS:
        by_variant = {}
        for variant in VARIANTS:
            control = [runs[seed]["control"][variant]["results"][nms] for seed in SEEDS]
            added = [runs[seed]["backgrounds"][variant]["results"][nms] for seed in SEEDS]
            control_map = [100 * row["map50_95"] for row in control]
            added_map = [100 * row["map50_95"] for row in added]
            control_bg = [confident_background(row) for row in control]
            added_bg = [confident_background(row) for row in added]
            by_variant[variant] = {
                "control_map50_95_pct": t_interval(control_map),
                "backgrounds_map50_95_pct": t_interval(added_map),
                "map50_95_delta_pp": t_interval(np.subtract(added_map, control_map)),
                "control_bg_at_50": t_interval(control_bg),
                "backgrounds_bg_at_50": t_interval(added_bg),
                "bg_at_50_delta": t_interval(np.subtract(added_bg, control_bg)),
                "bg_at_25_delta": t_interval([b["fixed_25"]["background"] - a["fixed_25"]["background"]
                                              for a,b in zip(control, added, strict=True)]),
                "matches_at_25_delta": t_interval([b["fixed_25"]["tp"] - a["fixed_25"]["tp"]
                                                   for a,b in zip(control, added, strict=True)]),
            }
        weighting_interaction = {}
        for metric in ("map50_95_delta_pp", "bg_at_50_delta"):
            effect = {v: np.asarray(s[metric]["by_seed"]) for v,s in by_variant.items()}
            weighting_interaction[metric] = t_interval(
                (effect["weighted"] + effect["weighted_resampled"] - effect["unweighted"] - effect["resampled"]) / 2
            )
        summary[nms] = {"by_variant": by_variant, "weighting_by_background_interaction": weighting_interaction}
    return summary


def read_ground_truth():
    gt = {}
    for row in read_csv(ADDED / "split_manifest.csv"):
        if row["split"] != "test":
            continue
        with Image.open(ADDED / row["image"]) as image:
            w, h = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                w,h = h,w
        boxes = []
        for line in (ADDED / row["label"]).read_text().splitlines():
            _, x, y, bw, bh = map(float, line.split())
            boxes.append(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h))
        gt[row["stem"]] = np.asarray(boxes, dtype=float).reshape(-1,4)
    assert len(gt) == 106 and sum(len(boxes) for boxes in gt.values()) == 577
    return gt


def exported_background_counts(path, gt):
    """Count saved detections with less than 0.10 IoU to every annotation."""
    counts = defaultdict(int, {image: 0 for image in gt})
    detections = read_json(path)
    for p in detections:
        if p["image_id"] not in gt or not 1 <= p["category_id"] <= 8:
            raise ValueError(f"Unexpected prediction image or class in {path}: {p}")
        if p["score"] < CONFIDENT:
            continue
        x,y,w,h = p["bbox"]
        boxes = gt[p["image_id"]]
        overlap = np.maximum(0, np.minimum((x+w,y+h), boxes[:,2:]) - np.maximum((x,y), boxes[:,:2])).prod(axis=1)
        union = w*h + (boxes[:,2:]-boxes[:,:2]).prod(axis=1) - overlap
        if np.max(overlap/np.maximum(union,1e-12), initial=0) < .10:
            counts[p["image_id"]] += 1
    return np.array([counts[image] for image in gt])


def summarize_final_seed(runs):
    gt = read_ground_truth()
    picks = np.random.default_rng(LAST_SEED).integers(0, len(gt), size=(BOOTS, len(gt)))
    summary = {}
    jobs = []
    for nms in NMS:
        summary[nms] = {}
        for variant in VARIANTS:
            counts = {}
            for arm in ARMS:
                metrics = runs[LAST_SEED][arm][variant]["results"][nms]
                path = ROOT / metrics["prediction_json"]
                assert digest(path) == metrics["prediction_json_sha256"]
                counts[arm] = exported_background_counts(path, gt)
                # Exported coordinates are scaled and rounded, so report any boundary differences.
                if nms == "0.60":
                    jobs.append((arm, variant, path))
            difference = counts["backgrounds"] - counts["control"]
            summary[nms][variant] = {
                "control": int(counts["control"].sum()), "backgrounds": int(counts["backgrounds"].sum()),
                "delta": int(difference.sum()),
                "delta_ci95": np.quantile(difference[picks].sum(axis=1), [.025,.975]).tolist(),
                "export_minus_validator": {
                    arm: int(values.sum()) - confident_background(runs[LAST_SEED][arm][variant]["results"][nms])
                    for arm, values in counts.items()
                },
                "per_image": {
                    arm: dict(zip(gt, values.tolist(), strict=True)) for arm, values in counts.items()
                },
            }
    return summary, jobs


def run_diagnostics(job):
    arm, variant, predictions = job
    directory = OUT / f"seed_{LAST_SEED}" / arm / variant / "prediction_diagnostics_nms_0.60"
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "BRIDGE_ROOT": str(ROOT), "BRIDGE_DATASET": str(ADDED),
           "BRIDGE_INFERENCE_SIZE": str(TRAIN_SIZE)}
    for script, args in (("tide", ["1", str(predictions)]), ("loose", [str(predictions)])):
        with (directory / f"{script}.txt").open("w", encoding="utf-8") as output:
            subprocess.run([sys.executable, str(SCRIPTS / f"{script}.py"), *args],
                           env=env, check=True, stdout=output, stderr=subprocess.STDOUT)
    print(f"Saved seed {LAST_SEED} diagnostics for {arm}/{variant}", flush=True)


def signed_interval(row):
    lo,hi = row["ci95"]
    return f"{row['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def display_report(summary, final_seed):
    lines = [
        "# Background training images across four seeds",
        "",
        "The experiment pairs the same checkpoint recipe with and without 44 background training images for each seed. "
        "All runs use the same deduplicated split, 1280-pixel training and inference, and the epoch-78 last checkpoint.",
        "Seed confidence intervals use paired Student t intervals across seeds 42, 43, 44, and 45. "
        "A negative background count change means fewer predictions at confidence at least 50% with IoU below 10% against every annotation.",
        "",
    ]
    for nms, section in summary.items():
        lines.extend([
            f"## NMS IoU {float(nms):.0%}", "",
            "| Variant | Mean mAP50–95 control → +44 | AP change in pp with 95% CI | Mean confident background boxes control → +44 | Background change with 95% CI |",
            "|---|---:|---:|---:|---:|",
        ])
        for v, row in section["by_variant"].items():
            lines.append(
                f"| {VARIANTS[v][0]} | {row['control_map50_95_pct']['mean']:.2f}% → "
                f"{row['backgrounds_map50_95_pct']['mean']:.2f}% | {signed_interval(row['map50_95_delta_pp'])} | "
                f"{row['control_bg_at_50']['mean']:.2f} → {row['backgrounds_bg_at_50']['mean']:.2f} | "
                f"{signed_interval(row['bg_at_50_delta'])} |"
            )
        interaction = section["weighting_by_background_interaction"]["map50_95_delta_pp"]
        lines.extend(["", f"The background AP effect with weighting minus the effect without weighting is "
                          f"{signed_interval(interaction)} percentage points, averaged over the two resampling settings.", ""])
        lines.extend([
            "| Variant | " + " | ".join(f"Seed {s} AP change in pp" for s in SEEDS) + " |",
            "|---|" + "---:|" * len(SEEDS),
        ])
        for v,row in section["by_variant"].items():
            values = " | ".join(f"{d:+.2f}" for d in row["map50_95_delta_pp"]["by_seed"])
            lines.append(f"| {VARIANTS[v][0]} | {values} |")
        lines.append("")
    lines.extend([
        "## Final-seed prediction bootstrap", "",
        "Paired percentile intervals resample the same 106 images together in both arms 10,000 times. "
        "These intervals describe the test-image sample for seed 45.",
        "",
        "| NMS IoU | Variant | Confident background boxes control → +44 | Count change with 95% CI |",
        "|---:|---|---:|---:|",
    ])
    for nms, variants in final_seed.items():
        for v,row in variants.items():
            lo,hi = row["delta_ci95"]
            lines.append(f"| {float(nms):.0%} | {VARIANTS[v][0]} | {row['control']} → {row['backgrounds']} | "
                         f"{row['delta']:+d} [{lo:+.0f}, {hi:+.0f}] |")
    lines.extend(["", "The background label is relative to the annotations. The intervals cover seed variation or image variation as indicated."])
    return "\n".join(lines) + "\n"


def main():
    runs = load_runs()
    summary = summarize_training(runs)
    final_seed, jobs = summarize_final_seed(runs)
    write_json(OUT / "metrics.json", {
        "seeds": SEEDS, "confident_background_score": CONFIDENT, "final_seed": LAST_SEED,
        "seed_intervals": summary, "final_seed_image_bootstrap": final_seed, "runs": runs,
    })
    markdown = display_report(summary, final_seed)
    index = ["", "## Seed 45 prediction exports and diagnostics", "",
             "| Variant | Training backgrounds | Prediction JSON at 70% NMS | Prediction JSON at 60% NMS | Diagnostics at 60% NMS |",
             "|---|---|---|---|---|"]
    for variant, (title, _, _) in VARIANTS.items():
        for arm in ARMS:
            metrics = runs[LAST_SEED][arm][variant]["results"]
            p70, p60 = ((ROOT / metrics[nms]["prediction_json"]).relative_to(OUT).as_posix() for nms in NMS)
            diag = f"seed_{LAST_SEED}/{arm}/{variant}/prediction_diagnostics_nms_0.60"
            index.append(f"| {title} | {44 if arm == 'backgrounds' else 0} | [JSON]({p70}) | [JSON]({p60}) | "
                         f"[TIDE]({diag}/tide.txt), [Loose]({diag}/loose.txt) |")
    markdown += "\n".join(index) + "\n"
    (OUT / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_diagnostics, jobs))


if __name__ == "__main__":
    main()
