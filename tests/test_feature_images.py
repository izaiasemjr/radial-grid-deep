"""Contract tests for descriptor identity, channel mapping and strict selection."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

MODULE = Path(__file__).resolve().parents[1] / "src/feature_images/run_feature_images.py"
SPEC = importlib.util.spec_from_file_location("feature_images", MODULE)
images = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(images)


def write_pcd(path, matrix, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("VERSION 0.7\nFIELDS fpfh\nSIZE 4\nTYPE F\nCOUNT 33\n"
              f"WIDTH {len(matrix)}\nHEIGHT 1\nPOINTS {len(matrix)}\n"
              f"DATA {'binary' if binary else 'ascii'}\n")
    with path.open("wb") as handle:
        handle.write(header.encode())
        if binary:
            handle.write(matrix.astype("<f4").tobytes())
        else:
            np.savetxt(handle, matrix, fmt="%.9g")


class FeatureImageTests(unittest.TestCase):
    def setUp(self):
        # Keep every test artifact inside radial-grid-deep.
        self.tmp = tempfile.TemporaryDirectory(dir=images.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "descriptors"
        self.output = self.root / "images"
        self.matrix = (np.arange(106 * 33).reshape(106, 33) % 97 + 1).astype(np.float32)

    def sample(self, name="bs000_N_N_0-desc.pcd", matrix=None, binary=False):
        path = self.source / name
        write_pcd(path, self.matrix if matrix is None else matrix, binary)
        return path

    def test_ascii_and_binary_preserve_values_and_row_order(self):
        for binary in (False, True):
            with self.subTest(binary=binary):
                path = self.sample(binary=binary)
                np.testing.assert_array_equal(images.read_fpfh(path), self.matrix)

    def test_export_shapes_histograms_roles_and_previews(self):
        self.sample()
        self.sample("bs000_N_N_1-desc.pcd", binary=True)
        self.sample("bs001_N_N_0-desc.pcd")
        self.sample("bs000_O_EYE_0-desc.pcd")
        self.sample("bs000_E_HAPPY_0-desc.pcd")
        summary = images.export_dataset(self.source, self.output)
        self.assertEqual((summary["samples"], summary["subjects"], summary["gallery"], summary["probe"]), (3, 2, 2, 1))
        with np.load(self.output / "dataset.npz", allow_pickle=False) as data:
            self.assertEqual(data["X"].shape, (3, 1, 106, 33))
            self.assertEqual(data["X_three_channel"].shape, (3, 3, 106, 11))
            self.assertEqual(data["X_raw"].dtype, np.float32)
            np.testing.assert_array_equal(data["X_raw"][0, 0], self.matrix)
            np.testing.assert_allclose(data["X"].reshape(3, 106, 3, 11).sum(-1), 1, atol=1e-6)
            for channel in range(3):
                np.testing.assert_array_equal(data["X_three_channel"][:, channel], data["X"][:, 0, :, channel*11:(channel+1)*11])
            np.testing.assert_array_equal(data["y"], [0, 0, 1])
            np.testing.assert_array_equal(data["roles"], ["gallery", "probe", "gallery"])
        np.testing.assert_array_equal(np.load(self.output / "arrays/bs000/bs000_N_N_0.npy"), self.matrix)
        with Image.open(self.output / "previews/bs000/bs000_N_N_0.png") as preview:
            self.assertEqual(preview.size, (33, 106))
        self.assertEqual(json.loads((self.output / "labels.json").read_text()), {"bs000": 0, "bs001": 1})

    def test_invalid_features_fail_without_publishing(self):
        for bad in (np.full((106, 33), np.nan), np.full((106, 33), np.inf),
                    -self.matrix, self.matrix[:105], np.zeros((106, 33))):
            with self.subTest(shape=bad.shape):
                self.sample(matrix=bad)
                with self.assertRaises(ValueError):
                    images.export_dataset(self.source, self.output)
                self.assertFalse(self.output.exists())

    def test_wrong_bin_count_and_compression_rejected(self):
        path = self.sample()
        original = path.read_bytes()
        for replacement in (original.replace(b"COUNT 33", b"COUNT 32"),
                            original.replace(b"DATA ascii", b"DATA binary_compressed")):
            path.write_bytes(replacement)
            with self.assertRaises(ValueError):
                images.read_fpfh(path)

    def test_duplicate_ids_and_missing_gallery_rejected(self):
        self.sample()
        duplicate = self.source / "duplicate/bs000_N_N_0-desc.pcd"
        write_pcd(duplicate, self.matrix)
        with self.assertRaises(ValueError):
            images.collect_sources(self.source)
        duplicate.unlink()
        self.sample("bs001_N_N_1-desc.pcd")
        with self.assertRaises(ValueError):
            images.collect_sources(self.source)

    def test_dry_run_and_safe_replacement(self):
        self.sample()
        images.export_dataset(self.source, self.output, dry_run=True)
        self.assertFalse(self.output.exists())
        images.export_dataset(self.source, self.output)
        images.export_dataset(self.source, self.output, dry_run=True)
        with self.assertRaises(ValueError):
            images.export_dataset(self.source, self.output)
        images.export_dataset(self.source, self.output, overwrite=True)
        self.assertTrue((self.output / "dataset.npz").is_file())
        with self.assertRaises(ValueError):
            images.export_dataset(self.source, images.ROOT.parent / "outside-radial", dry_run=True)
        with self.assertRaises(ValueError):
            images.export_dataset(self.source, self.root, overwrite=True)

    def test_nominal_geometry_matches_classical_ring_order(self):
        layout = images.row_layout()
        self.assertEqual(len(layout), 106)
        self.assertEqual([sum(row["ring"] == ring for row in layout) for ring in range(7)], [1, 6, 9, 18, 24, 24, 24])
        self.assertEqual(layout[1]["radius"], 11)
        self.assertEqual(layout[6]["angle_degrees"], 300)
        self.assertEqual(layout[7]["angle_degrees"], 0)
        self.assertEqual(layout[-1]["radius"], 66)


if __name__ == "__main__":
    unittest.main()
