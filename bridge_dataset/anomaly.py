"""Training-free local anomaly signals. No annotations enter score computation."""

from pathlib import Path
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

from .data import CLASS_NAMES
from .visualize import COLORS

METHODS = ("gradient", "raw", "projected")


def resized_shape(width, height, longest):
    scale = longest / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def preprocess(rgb, longest):
    """Shared RGB resize, [0,1] grayscale and central-difference gradient."""
    height, width = rgb.shape[:2]
    resized = Image.fromarray(rgb).resize(resized_shape(width, height, longest), Image.Resampling.LANCZOS)
    gray = np.asarray(resized.convert("L"), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    return np.asarray(resized), gray, np.hypot(gx, gy)


def patch_vectors(array, patch, stride=None):
    stride = stride or patch // 2
    if patch < 2 or stride < 1 or min(array.shape) < patch:
        raise ValueError("Patch and stride must fit the image.")
    windows = sliding_window_view(array, (patch, patch))[::stride, ::stride]
    return np.ascontiguousarray(windows.reshape(*windows.shape[:2], patch * patch))


def surrounding_mean(descriptors, radius=2):
    """Truncated square grid neighborhood, query excluded; no image padding."""
    if radius < 1:
        raise ValueError("Neighborhood radius must be positive.")
    h, w, _ = descriptors.shape
    y, x = np.arange(h), np.arange(w)
    y0, y1 = np.maximum(0, y-radius), np.minimum(h, y+radius+1)
    x0, x1 = np.maximum(0, x-radius), np.minimum(w, x+radius+1)
    # The zero border belongs only to the integral sum, never to descriptors.
    integral = np.pad(descriptors.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    sums = (integral[y1[:, None], x1] - integral[y0[:, None], x1]
            - integral[y1[:, None], x0] + integral[y0[:, None], x0])
    count = (y1-y0)[:, None] * (x1-x0) - 1
    if np.any(count == 0):
        raise ValueError("Grid needs at least two patches for a background neighborhood.")
    return (sums-descriptors) / count[..., None]


def projection_matrix(patch, output_dim=64, seed=42):
    if output_dim < 1:
        raise ValueError("Projection dimension must be positive.")
    return (np.random.default_rng(seed).standard_normal((patch*patch, output_dim)) / np.sqrt(output_dim)).astype(np.float32)


def score(preprocessed, patch, method, projection=None, radius=2, stride=None):
    _, gray, gradient = preprocessed
    if method == "gradient":
        descriptors = patch_vectors(gradient, patch, stride).mean(-1, keepdims=True)
        return np.abs(descriptors-surrounding_mean(descriptors, radius))[..., 0]
    descriptors = patch_vectors(gray, patch, stride)
    if method == "projected":
        if projection is None or projection.shape[0] != patch*patch:
            raise ValueError("A matching fixed projection matrix is required.")
        descriptors = descriptors @ projection
    elif method != "raw":
        raise ValueError(f"Unknown signal: {method}")
    difference = descriptors-surrounding_mean(descriptors, radius)
    return np.linalg.norm(difference, axis=-1) / patch


def train_size_statistics(dataset, train_stems, longest):
    """Same polygon geometry as the existing inspection, after actual resizing."""
    records = []
    for sample in dataset.samples:
        if sample.stem not in train_stems:
            continue
        width, height = resized_shape(sample.width, sample.height, longest)
        for polygon in sample.polygons:
            x0, y0, x1, y1 = polygon.bounds
            bw, bh = (x1-x0)*width, (y1-y0)*height
            records.append(dict(stem=sample.stem, line=polygon.line, class_id=polygon.class_id,
                                class_name=CLASS_NAMES[polygon.class_id], longest=longest,
                                area_px2=polygon.area*width*height, box_width_px=bw, box_height_px=bh,
                                box_short_px=min(bw, bh), box_long_px=max(bw, bh)))
    return records


def percentiles(records):
    rows = []
    for class_id, name in [(-1, "All"), *CLASS_NAMES.items()]:
        selected = [r for r in records if class_id == -1 or r["class_id"] == class_id]
        for metric in ("area_px2", "box_width_px", "box_height_px", "box_short_px", "box_long_px"):
            values = [r[metric] for r in selected]
            row = dict(class_id=class_id, class_name=name, metric=metric, count=len(values), longest=records[0]["longest"] if records else None)
            row.update({f"p{p}": float(np.percentile(values, p)) if values else None for p in (10, 25, 50, 75, 90)})
            rows.append(row)
    return rows


def overlay(ax, sample, width, height, labels=False):
    from matplotlib.patches import Polygon
    for polygon in sample.polygons:
        points = np.asarray(polygon.vertices)*[width, height]
        color = COLORS[polygon.class_id]
        ax.add_patch(Polygon(points, fill=False, edgecolor=color, linewidth=0.8))
        if labels:
            x, y = points.min(0)
            ax.text(max(0, x), max(0, y), CLASS_NAMES[polygon.class_id], fontsize=6, color="white",
                    bbox=dict(facecolor=color, alpha=0.8, pad=1, edgecolor="none"), clip_on=True)


def comparison_figure(rgb, sample, longest, patch, maps, scales, radius=2, outlines=True, zoom=None):
    import matplotlib.pyplot as plt
    resized = preprocess(rgb, longest)[0]
    h, w = resized.shape[:2]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), layout="constrained")
    axes[0].imshow(resized, extent=(0, w, h, 0))
    overlay(axes[0], sample, w, h, True)
    axes[0].set_title("Resized image + ground truth")
    for ax, method in zip(axes[1:], METHODS):
        values = maps[method]
        stride = patch//2
        left = (patch-stride)/2
        extent = (left, left+values.shape[1]*stride, left+values.shape[0]*stride, left)
        vmax = scales["gradient" if method == "gradient" else "distance"]
        artist = ax.imshow(values, extent=extent, interpolation="nearest", vmin=0, vmax=vmax, cmap="magma")
        if outlines:
            overlay(ax, sample, w, h)
        ax.set_title({"gradient":"Local gradient deviation", "raw":"Raw pixel RMS distance", "projected":"Projected RMS distance"}[method])
        fig.colorbar(artist, ax=ax, shrink=0.75, label="Score (not probability)", extend="max")
        ax.set_facecolor("#eeeeee")
    for ax in axes:
        ax.set(xlim=(0, w), ylim=(h, 0), xlabel="Resized x (px)", ylabel="Resized y (px)")
        if zoom:
            ax.set(xlim=(zoom[0], zoom[2]), ylim=(zoom[3], zoom[1]))
    fig.suptitle(f"{sample.stem} | longest side {longest}px | patch {patch}px | stride {patch//2}px | radius {radius} grid steps\nFixed display limits; clipped colors only, saved scores unchanged. Gray margins: no patch centers.", fontsize=10)
    return fig


def timing_figure(rows):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, longest in zip(axes, (640, 1280)):
        patches = sorted({r["patch"] for r in rows if r["longest"] == longest})
        for index, method in enumerate(METHODS):
            values = [next(r["median_ms"] for r in rows if r["longest"] == longest and r["patch"] == p and r["method"] == method) for p in patches]
            ax.bar(np.arange(len(patches))+(index-1)*0.25, values, width=0.25, label=method)
        ax.set(xticks=np.arange(len(patches)), xticklabels=patches, xlabel="Patch side (px)", ylabel="Median total ms / image", title=f"Longest side {longest}px")
        ax.legend()
    return fig


def size_distribution_figure(records, metric="box_short_px"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for ax, (class_id, name) in zip(axes.flat, CLASS_NAMES.items()):
        values = [r[metric] for r in records if int(r['class_id']) == class_id and float(r[metric]) > 0]
        if values:
            values = np.asarray(values,dtype=float)
            lo,hi=values.min(),values.max()
            ax.hist(values,bins=np.geomspace(lo*0.99,hi*1.01,20),color=COLORS[class_id])
            ax.set_xscale('log')
        ax.set(title=name,xlabel=metric+' (resized '+('px²' if metric=='area_px2' else 'px')+')',ylabel='Train instances')
    fig.suptitle('Training annotations only: '+metric)
    return fig


def patch_comparison_figure(sample, width, height, maps_by_patch, scales, zoom):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(maps_by_patch),3,figsize=(11,8),squeeze=False,layout='constrained')
    for row,(patch,maps) in zip(axes,maps_by_patch.items()):
        for ax,method in zip(row,METHODS):
            values=maps[method]
            stride=patch//2
            left=(patch-stride)/2
            vmax=scales['gradient' if method=='gradient' else 'distance']
            artist=ax.imshow(values,extent=(left,left+values.shape[1]*stride,left+values.shape[0]*stride,left),interpolation='nearest',cmap='magma',vmin=0,vmax=vmax)
            overlay(ax,sample,width,height)
            ax.set(xlim=(zoom[0],zoom[2]),ylim=(zoom[3],zoom[1]),title=f'{method} | patch {patch}px',xlabel='Resized x (px)',ylabel='Resized y (px)')
            ax.set_facecolor('#eeeeee')
            fig.colorbar(artist,ax=ax,shrink=0.8,extend='max')
    fig.suptitle(f'{sample.stem}: small-defect crop, longest side 1280px; same score scales')
    return fig
