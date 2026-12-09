"""Run the seven-epoch, native-pixel YOLO11n tiling experiment in rcl."""

from pathlib import Path
from unittest.mock import patch

import psutil
from ultralytics import YOLO
from ultralytics.data.base import BaseDataset


def check_exact_tile_cache(dataset, safety_margin=1.0):
    """Keep Ultralytics' memory margin and check every source shape."""
    sources = {label["source_index"]: label["source_shape"] for label in dataset.labels}
    decoded = sum(h * w * dataset.channels for h, w in sources.values())
    required = decoded * (1 + safety_margin)
    available = psutil.virtual_memory().available
    print(
        f"{dataset.prefix}Exact native RAM check: {decoded / 2**30:.2f} GiB decoded, "
        f"{required / 2**30:.2f} GiB with margin, {available / 2**30:.2f} GiB available.",
        flush=True,
    )
    if required > available:
        raise RuntimeError("Insufficient RAM for the native tile cache with Ultralytics' safety margin.")
    return True


def main():
    root = Path(__file__).resolve().parents[1]
    model = YOLO(root / "yolo11n.pt")
    # Zero workers avoids copying the native-resolution cache into worker processes.
    with patch.object(BaseDataset, "check_cache_ram", check_exact_tile_cache):
        model.train(
            data=str(root / "data" / "bridge_yolo_detect" / "data.yaml"),
            project=str(root / "reports" / "training"),
            name="uav_yolo11n_1280_native_tiles_ram",
            epochs=7,
            patience=4,
            imgsz=1280,
            tile=1280,
            batch=16,
            device=0,
            workers=0,
            seed=42,
            cache="ram",
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
            close_mosaic=0,
            warmup_epochs=0.27,
        )


if __name__ == "__main__":
    main()
