from pathlib import Path
import tempfile
import unittest
import zipfile
from io import BytesIO

import numpy as np
from PIL import Image

from latentlens.data import DIGITS, load_split
from scripts.prepare import prepare


class SnapshotTests(unittest.TestCase):
    def test_only_training_and_validation_pixels_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "example.zip"
            out = Path(tmp) / "snapshot.npz"
            with zipfile.ZipFile(source, "w") as archive:
                for split in ("train", "val", "test"):
                    for digit in DIGITS:
                        data = BytesIO()
                        Image.new("L", (28, 28), int(digit) * 20).save(data, "PNG")
                        archive.writestr(
                            f"private/{split}/{digit}/image.png", data.getvalue()
                        )
            prepare(source, out)
            with np.load(out, allow_pickle=False) as snapshot:
                self.assertEqual(
                    set(snapshot.files), {"train", "val", "train_labels", "val_labels"}
                )
            for split in ("train", "val"):
                for flat in (True, False):
                    expected = load_split(source, split, flat=flat)
                    actual = load_split(out, split, flat=flat)
                    for a, b in zip(actual, expected):
                        np.testing.assert_array_equal(a, b)
            with self.assertRaisesRegex(ValueError, "train and val only"):
                load_split(out, "test")
            with self.assertRaises(FileExistsError):
                prepare(source, out)

    def test_invalid_class_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(
                path,
                val=np.zeros((1, 784), np.uint8),
                val_labels=np.array([5], np.uint8),
            )
            with self.assertRaisesRegex(ValueError, "Invalid digit"):
                load_split(path, "val")
