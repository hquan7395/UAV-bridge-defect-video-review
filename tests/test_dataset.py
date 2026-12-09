"""Safety and format behavior on tiny temporary datasets, without training."""

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from bridge_dataset.data import CLASS_NAMES, export_tables, load_dataset, parse_label
from bridge_dataset.prepare import prepare_dataset, split_assignments, verify_prepared
from bridge_dataset.visualize import class_examples, issues_table, random_gallery, summary_figures

TRIANGLE = "0 0.1 0.1 0.8 0.1 0.4 0.8\n"


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()

    def tearDown(self):
        # TemporaryDirectory owns only a newly created child of this workspace.
        self.temp.cleanup()
        plt.close("all")

    def sample(self, stem, label=TRIANGLE, folder="", color="white"):
        directory = self.source / folder
        directory.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 60), color).save(directory / f"{stem}.jpg")
        if label is not None:
            (directory / f"{stem}.txt").write_bytes(label.encode())

    def test_invalid_annotation_cases(self):
        cases = {
            "0.0 0 0 1 0 0 1": "invalid_class", "8 0 0 1 0 0 1": "unknown_class",
            "0 .5 .5 .2 .2": "invalid_format", "0 0 0 1 0 0": "invalid_format",
            "0 0 0 nan 0 0 1": "invalid_coordinate", "0 0 0 inf 0 0 1": "invalid_coordinate",
            "0 0 0 1.1 0 0 1": "invalid_coordinate", "0 0 0 oops 0 0 1": "nonnumeric_coordinate",
            "0 0 0 1 1 0 0": "too_few_vertices", "0 0 0 .5 .5 1 1": "zero_area",
        }
        path = self.source / "label.txt"
        for row, expected in cases.items():
            with self.subTest(row=row):
                path.write_text(row)
                polygons, status, issues, _ = parse_label(path)
                self.assertEqual(status, "invalid")
                self.assertEqual(polygons, [])
                self.assertIn(expected, {i.code for i in issues})

    def test_empty_missing_and_repeated_rows_are_distinct(self):
        self.sample("empty", " \n")
        self.sample("missing", None)
        self.sample("repeated", TRIANGLE * 2)
        dataset = load_dataset(self.source)
        samples = {s.stem: s for s in dataset.samples}
        self.assertEqual(samples["empty"].label_status, "empty")
        self.assertTrue(samples["empty"].eligible)
        self.assertEqual(samples["missing"].label_status, "missing")
        self.assertFalse(samples["missing"].eligible)
        self.assertEqual(len(samples["repeated"].polygons), 2)
        self.assertIn("repeated_row", {i.code for i in dataset.issues})

    def test_roundoff_is_reported_and_strict_mode_blocks(self):
        self.sample("roundoff", "0 -1e-16 0 1 0 0 1\n")
        dataset = load_dataset(self.source)
        self.assertFalse(dataset.errors)
        self.assertEqual(dataset.samples[0].polygons[0].vertices[0][0], -1e-16)
        self.assertIn("coordinate_roundoff", {i.code for i in dataset.issues})
        strict = load_dataset(self.source, coordinate_tolerance=0)
        self.assertTrue(strict.errors)

    def test_recursive_pairs_duplicate_stems_orphans_corruption(self):
        self.sample("paired", folder="nested")
        self.sample("duplicate", folder="a")
        self.sample("DUPLICATE", folder="b")
        (self.source / "orphan.txt").write_text(TRIANGLE)
        (self.source / "broken.jpg").write_text("not an image")
        (self.source / "broken.txt").write_text(TRIANGLE)
        dataset = load_dataset(self.source)
        self.assertEqual(sum(s.eligible for s in dataset.samples), 1)
        self.assertTrue({"duplicate_image_stem", "duplicate_label_stem", "missing_image", "unreadable_image"} <= {i.code for i in dataset.errors})

    def test_metadata_conflict_blocks_without_remapping(self):
        self.sample("a")
        self.sample("b")
        (self.source / "data.yaml").write_text("names: [Wrong]\n")
        dataset = load_dataset(self.source)
        with self.assertRaisesRegex(ValueError, "blocked"):
            prepare_dataset(dataset, self.root / "prepared", check_ultralytics=False)
        self.assertEqual(dataset.samples[0].polygons[0].class_id, 0)
        self.assertFalse((self.root / "prepared").exists())

    def test_split_rounding_determinism_and_ratio_errors(self):
        stems = [f"image_{i}" for i in range(663)]
        assignments = split_assignments(stems)
        self.assertEqual(list(assignments.values()).count("train"), 530)
        self.assertEqual(assignments, split_assignments(list(reversed(stems))))
        self.assertNotEqual(assignments, split_assignments(stems, seed=43))
        for ratios in ((0.8, 0.3), (float("nan"), 0.2), (1, 0)):
            with self.assertRaises(ValueError):
                split_assignments(stems, *ratios)
        with self.assertRaises(ValueError):
            split_assignments(["single"])
        with self.assertRaises(ValueError):
            split_assignments(["case", "CASE"])

    def test_preparation_preserves_bytes_and_detects_tampering(self):
        self.sample("a", TRIANGLE.replace("\n", "\r\n"), folder="nested")
        self.sample("b", "")
        self.sample("c", TRIANGLE)
        dataset = load_dataset(self.source)
        output = self.root / "prepared"
        result = prepare_dataset(dataset, output, check_ultralytics=False)
        self.assertEqual((result["train_images"], result["val_images"]), (2, 1))
        manifest = json.loads((output / "split_manifest.json").read_text())
        self.assertEqual(manifest["exclusions"], [])
        self.assertEqual(len(manifest["class_counts"]["val"]), len(CLASS_NAMES))
        self.assertEqual(result["duplicate_groups_crossing_splits"], 1)
        for record in manifest["samples"]:
            self.assertEqual(Path(record["source_label"]).read_bytes(), Path(record["destination_label"]).read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_dataset(dataset, output)
        Path(manifest["samples"][0]["destination_label"]).write_text(TRIANGLE * 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_prepared(output, check_ultralytics=False)

    def test_invalid_sample_requires_explicit_recorded_exclusion(self):
        self.sample("a")
        self.sample("b")
        self.sample("bad", "0 0 0 1 1\n")
        dataset = load_dataset(self.source)
        output = self.root / "prepared"
        with self.assertRaisesRegex(ValueError, "No samples silently excluded"):
            prepare_dataset(dataset, output, check_ultralytics=False)
        self.assertFalse(output.exists())
        prepare_dataset(dataset, output, exclude_stems=["bad"], check_ultralytics=False)
        manifest = json.loads((output / "split_manifest.json").read_text())
        self.assertEqual([e["stem"] for e in manifest["exclusions"]], ["bad"])
        self.assertEqual(set(manifest["eligible_stems"]), {"a", "b"})

    def test_empty_dataset_and_negative_only_figures_and_tables(self):
        for stage in ("empty", "negative"):
            if stage == "negative":
                self.sample("negative", "")
            dataset = load_dataset(self.source)
            export_tables(dataset, self.root / stage)
            figures = [random_gallery(dataset), class_examples(dataset), issues_table(dataset), *summary_figures(dataset).values()]
            for figure in figures:
                figure.canvas.draw()
                plt.close(figure)
            self.assertTrue((self.root / stage / "instances.csv").read_text().startswith("stem,line"))

    def test_no_output_inside_originals(self):
        self.sample("a")
        self.sample("b")
        dataset = load_dataset(self.source)
        with self.assertRaises(ValueError):
            prepare_dataset(dataset, self.source / "prepared", check_ultralytics=False)
        with self.assertRaises(ValueError):
            export_tables(dataset, self.source)


if __name__ == "__main__":
    unittest.main()
