"""Matplotlib figures using the same polygon objects as dataset preparation."""

from __future__ import annotations

import math
import random
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as PolygonPatch, Rectangle
from PIL import Image

from .data import CLASS_NAMES, class_counts, instance_rows

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a68c00", "#a65628", "#f781bf"]


def draw_sample(ax, sample, boxes=False, bounds=None):
    with Image.open(sample.images[0]) as image:
        ax.imshow(image.convert("RGB"))
    viewport = bounds or (0, 0, sample.width, sample.height)
    label_height = (viewport[3] - viewport[1]) * 0.045
    placed = []
    for polygon in sample.polygons:
        points = np.asarray(polygon.vertices) * [sample.width, sample.height]
        color = COLORS[polygon.class_id]
        ax.add_patch(PolygonPatch(points, closed=True, fill=False, edgecolor=color, linewidth=1.4))
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        if boxes:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linestyle="--", linewidth=0.9))
        if bounds is None or (x2 >= bounds[0] and x1 <= bounds[2] and y2 >= bounds[1] and y1 <= bounds[3]):
            label_width = (viewport[2] - viewport[0]) * (0.018 * len(CLASS_NAMES[polygon.class_id]) + 0.025)
            tx = min(max(x1, viewport[0]), viewport[2] - label_width)
            ty = min(max(y1, viewport[1]), viewport[3] - label_height)
            for _ in range(len(placed) + 1):
                if not any(tx < px + pw and tx + label_width > px and ty < py + label_height and ty + label_height > py for px, py, pw in placed):
                    break
                ty += label_height
                if ty + label_height > viewport[3]:
                    ty = viewport[1]
            placed.append((tx, ty, label_width))
            if abs(ty - y1) > label_height:
                ax.plot([x1, tx], [y1, ty], color=color, linewidth=0.7)
            ax.text(tx, ty, CLASS_NAMES[polygon.class_id], color="white", fontsize=7, va="top", clip_on=True,
                    bbox={"facecolor": color, "alpha": 0.85, "pad": 1, "edgecolor": "none"})
    if bounds:
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[3], bounds[1])
    ax.set_title(f"{sample.stem} | {len(sample.polygons)} instances | {sample.label_status}", fontsize=9)
    ax.set_xlabel("x (original image px)")
    ax.set_ylabel("y (original image px)")


def _grid(count, cols=3, cell_size=(5, 3.4)):
    count = max(1, count)
    cols = min(cols, count)
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * cell_size[0], rows * cell_size[1]), squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    return fig, list(axes.flat)


def _readable(dataset):
    return [s for s in dataset.samples if len(s.images) == 1 and s.width is not None]


def random_gallery(dataset, count=6, seed=42, boxes=False):
    candidates = sorted(_readable(dataset), key=lambda s: (s.stem.casefold(), s.stem))
    chosen = random.Random(seed).sample(candidates, min(max(0, count), len(candidates)))
    fig, axes = _grid(len(chosen))
    for ax, sample in zip(axes, chosen):
        ax.set_visible(True)
        draw_sample(ax, sample, boxes)
    fig.suptitle(f"Reproducible polygon gallery (seed {seed})" if chosen else "No readable images")
    return fig


def _zoom_bounds(sample, polygon, padding=0.25):
    x1, y1, x2, y2 = polygon.bounds
    x1, x2, y1, y2 = x1 * sample.width, x2 * sample.width, y1 * sample.height, y2 * sample.height
    width = (x2 - x1) + 2 * max(20, (x2 - x1) * padding)
    height = (y2 - y1) + 2 * max(20, (y2 - y1) * padding)
    # Include context and avoid unreadably thin crop panels, without stretching pixels.
    width, height = min(sample.width, max(width, height * 1.5)), min(sample.height, max(height, width / 1.5))
    left = max(0, min((x1 + x2 - width) / 2, sample.width - width))
    top = max(0, min((y1 + y2 - height) / 2, sample.height - height))
    return left, top, left + width, top + height


def inspect_image(dataset, stem="bd_img_0001", boxes=False, max_regions=4):
    """Show full image and up to max_regions polygons, largest area first."""
    matches = [s for s in _readable(dataset) if s.stem.casefold() == stem.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one readable image for {stem!r}; found {len(matches)}.")
    sample = matches[0]
    regions = sorted(sample.polygons, key=lambda p: (-p.area, p.line))[:max(0, max_regions)]
    fig, axes = _grid(1 + len(regions), cols=2, cell_size=(7, 4.5))
    axes[0].set_visible(True)
    draw_sample(axes[0], sample, boxes)
    for ax, polygon in zip(axes[1:], regions):
        ax.set_visible(True)
        draw_sample(ax, sample, boxes, _zoom_bounds(sample, polygon))
        ax.set_title(f"{CLASS_NAMES[polygon.class_id]} | annotation line {polygon.line}")
    fig.suptitle(f"{stem}: full image and annotated-region zooms")
    return fig


def class_examples(dataset, boxes=False):
    examples = []
    for class_id, name in CLASS_NAMES.items():
        match = next(((s, p) for s in _readable(dataset) for p in s.polygons if p.class_id == class_id), None)
        if match:
            examples.append((name, *match))
    fig, axes = _grid(len(examples), cols=2, cell_size=(7, 4))
    for ax, (name, sample, polygon) in zip(axes, examples):
        ax.set_visible(True)
        draw_sample(ax, sample, boxes, _zoom_bounds(sample, polygon))
        ax.set_title(f"{name} | {sample.stem} | line {polygon.line}")
    fig.suptitle("Examples of every observed class" if examples else "No valid polygon annotations")
    return fig


def summary_figures(dataset):
    figures = {}
    counts = class_counts(dataset.samples)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, key, title in zip(axes, ("instances", "images"), ("Annotated instances", "Images containing each class")):
        bars = ax.barh(list(CLASS_NAMES.values()), [row[key] for row in counts], color=COLORS)
        ax.bar_label(bars, padding=3)
        ax.margins(x=0.18)
        ax.set_xlabel(f"Count ({key})")
        ax.set_title(title)
        ax.invert_yaxis()
    figures["class_counts"] = fig

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    counts_per_image = [len(s.polygons) for s in _readable(dataset)]
    if counts_per_image:
        ax.hist(counts_per_image, bins=np.arange(max(counts_per_image) + 2) - 0.5, color="#377eb8", edgecolor="white")
    else:
        ax.text(0.5, 0.5, "No readable images", ha="center")
    ax.set(xlabel="Valid annotation rows per image (repeated rows retained)", ylabel="Images", title="Instances per image")
    figures["instances_per_image"] = fig

    rows = instance_rows(dataset)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key, label, factor in zip(axes, ("polygon_area_fraction", "polygon_area_px2"), ("Polygon area (% of image)", "Polygon area (original px²)"), (100, 1)):
        values = [r[key] * factor for r in rows if r[key] > 0]
        if values:
            lo, hi = min(values), max(values)
            if lo == hi:
                lo, hi = lo * 0.9, hi * 1.1
            ax.hist(values, bins=np.geomspace(lo, hi, 30), color="#4daf4a", edgecolor="white")
            ax.set_xscale("log")
        else:
            ax.text(0.5, 0.5, "No valid polygons", ha="center")
        ax.set(xlabel=label, ylabel="Annotated instances", title="Defect-region size (logarithmic x axis)")
    figures["region_sizes"] = fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    resolutions = Counter((s.width, s.height) for s in _readable(dataset))
    placed_resolutions = []
    for (width, height), number in sorted(resolutions.items()):
        axes[0].scatter(width, height, s=30 + 5 * number, alpha=0.65, color="#377eb8")
        nearby = any(abs(width - w) < 700 and abs(height - h) < 200 for w, h in placed_resolutions)
        rightmost = width == max(w for w, h in resolutions)
        axes[0].annotate(f"{number} images", (width, height), xytext=(-5 if rightmost else 5, -16 if nearby or rightmost else 5),
                         ha="right" if rightmost else "left", textcoords="offset points", fontsize=8)
        placed_resolutions.append((width, height))
    axes[0].set(xlabel="Image width (px)", ylabel="Image height (px)", title="Resolutions (marker area reflects count)")
    if resolutions:
        axes[1].hist([[s.width for s in _readable(dataset)], [s.height for s in _readable(dataset)]], bins=15, label=["Width", "Height"], color=["#377eb8", "#ff7f00"])
        axes[1].legend()
    axes[1].set(xlabel="Dimension (px)", ylabel="Images", title="Image dimensions")
    figures["image_resolutions"] = fig

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for row_index, size in enumerate((640, 960)):
        for ax, axis in zip(axes[row_index], ("width", "height", "short_side")):
            values = [r[f"box_{axis}_{size}_px"] for r in rows]
            if values:
                ax.hist(values, bins=30, color="#984ea3", edgecolor="white")
            else:
                ax.text(0.5, 0.5, "No valid polygons", ha="center")
            ax.set(xlabel=f"Enclosing-box {axis.replace('_', ' ')} (resized px)", ylabel="Instances", title=f"{size} × {size} letterbox estimate")
    fig.suptitle("Aspect-preserving scale = input size / max(image width, image height)")
    figures["resized_box_dimensions"] = fig
    return figures


def issues_table(dataset, limit=15):
    rows = [[i.severity, i.stem or "dataset", str(i.line or ""), i.code, textwrap.fill(i.detail, 58)] for i in dataset.issues[:limit]]
    if not rows:
        rows = [["—", "—", "—", "—", "No loading or polygon issues."]]
    heights = [max(row[-1].count("\n") + 1, 1) for row in rows]
    fig, ax = plt.subplots(figsize=(15, 1.1 + 0.3 * sum(heights)), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Severity", "Stem", "Line", "Issue", "Detail"], colWidths=[0.07, 0.12, 0.04, 0.2, 0.57], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (r, c), cell in table.get_celld().items():
        cell.set_height((heights[r - 1] if r else 1) / (sum(heights) + 2))
        if r == 0:
            cell.set_facecolor("#e6edf4")
    ax.set_title(f"Loading notes and questionable samples ({len(dataset.issues)} total; first {limit} shown)")
    return fig


def export_figures(dataset, output, seed=42, boxes=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = {"gallery": random_gallery(dataset, seed=seed, boxes=boxes),
               "class_examples": class_examples(dataset, boxes=boxes),
               **summary_figures(dataset), "loading_notes": issues_table(dataset)}
    readable = _readable(dataset)
    if readable:
        sample = next((s for s in readable if s.stem == "bd_img_0001"), readable[0])
        figures["image_zoom"] = inspect_image(dataset, sample.stem, boxes)
    for name, figure in figures.items():
        figure.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)
    return output
