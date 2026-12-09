"""Run with python -m bridge_dataset inspect|prepare|prepare-detect|verify."""

import argparse
import json
import sys
from pathlib import Path

from .data import export_tables, load_dataset
from .prepare import prepare_dataset, verify_prepared

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "01_curated_dataset_images_annotations"
DEFAULT_OUTPUT = ROOT / "data" / "bridge_yolo"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bridge polygon visualization and reproducible YOLO preparation (no training).")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Export visualization PNGs and summary CSVs; no standalone audit.")
    prepare = sub.add_parser("prepare", help="Copy a deterministic train/validation split.")
    detect = sub.add_parser("prepare-detect", help="Convert prepared polygons into YOLO detection boxes.")
    verify = sub.add_parser("verify", help="Recheck an existing prepared dataset.")
    for command in (inspect, prepare):
        command.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
        command.add_argument("--metadata", type=Path, action="append", default=[], help="Additional dataset metadata file to compare with the confirmed class map.")
        command.add_argument("--coordinate-tolerance", type=float, default=1e-12, help="Boundary rounding tolerance; use 0 for strict [0,1]. Coordinates are never changed.")
        command.add_argument("--seed", type=int, default=42)
    inspect.add_argument("--reports", type=Path, default=ROOT / "reports" / "inspection")
    inspect.add_argument("--boxes", action="store_true", help="Draw dashed enclosing boxes for visualization only.")
    inspect.add_argument("--tables-only", action="store_true")
    prepare.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    prepare.add_argument("--train-ratio", type=float, default=0.8)
    prepare.add_argument("--val-ratio", type=float, default=0.2)
    prepare.add_argument("--exclude-stem", action="append", default=[], help="Explicit whole-sample exclusion, recorded in the manifest; may be repeated.")
    verify.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    detect.add_argument("--prepared", type=Path, default=DEFAULT_OUTPUT, help="Prepared polygon dataset.")
    detect.add_argument("--output", type=Path, default=ROOT / "data" / "bridge_yolo_detect")
    for command in (prepare, verify):
        command.add_argument("--skip-ultralytics", action="store_true", help="Skip the optional installed-Ultralytics loading check.")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify_prepared(args.output, not args.skip_ultralytics)
        elif args.command == "prepare-detect":
            from .detection import prepare_detection
            result = prepare_detection(args.prepared, args.output)
        else:
            metadata = sorted(ROOT.glob("*.yaml")) + sorted(ROOT.glob("*.yml")) + sorted(ROOT.glob("*.names"))
            dataset = load_dataset(args.source, metadata + args.metadata, args.coordinate_tolerance)
            if args.command == "inspect":
                export_tables(dataset, args.reports)
                if not args.tables_only:
                    import matplotlib
                    matplotlib.use("Agg")
                    from .visualize import export_figures
                    export_figures(dataset, args.reports / "figures", args.seed, args.boxes)
                result = {**dataset.summary, "reports": str(args.reports.resolve())}
            else:
                result = prepare_dataset(dataset, args.output, args.train_ratio, args.val_ratio, args.seed, args.exclude_stem, not args.skip_ultralytics)
        print(json.dumps(result, indent=2))
        return 1 if args.command == "inspect" and dataset.errors else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
