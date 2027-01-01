from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

DIGITS = ("1", "3", "4", "8", "9")


# Read either lab archive directly, keeping a consistent label order.
def load_split_from_zip(zip_path, split_name, class_names=DIGITS, *, flat=True):
    if split_name not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test")
    images, labels = [], []
    with ZipFile(zip_path) as zf:
        paths = sorted(PurePosixPath(name) for name in zf.namelist())
        for label, name in enumerate(class_names):
            start = len(images)
            for path in paths:
                if path.parts[-3:-1] != (split_name, name) or "__MACOSX" in path.parts:
                    continue
                if path.name.startswith(".") or path.suffix.lower() not in (
                    ".jpg",
                    ".jpeg",
                    ".png",
                ):
                    continue
                with zf.open(str(path)) as file, Image.open(file) as im:
                    image = im.convert("L").resize((28, 28))
                    images.append(np.asarray(image, dtype=np.float32) / 255.0)
                labels.append(label)
            if start == len(images):
                raise ValueError(f"No images for {split_name}/{name}")
    X = np.asarray(images, dtype=np.float32)
    return (X.reshape(len(X), 784) if flat else X[..., None]), np.asarray(
        labels, dtype=np.int64
    )


# The portable snapshot preserves label and row order without filenames or test data.
DEFAULT_DATA = (
    Path("data/digits.zip")
    if Path("data/digits.zip").is_file()
    else Path("reference/digits.npz")
)


def load_split(path, split, *, flat=True):
    if Path(path).suffix.lower() != ".npz":
        return load_split_from_zip(path, split, flat=flat)
    if split not in ("train", "val"):
        raise ValueError(
            "The snapshot contains train and val only. Use --data with a separate ZIP for test evaluation."
        )
    with np.load(path, allow_pickle=False) as data:
        pixels = data[split]
        labels = data[split + "_labels"]
    if (
        pixels.dtype != np.uint8
        or pixels.shape != (len(labels), 784)
        or labels.ndim != 1
        or labels.dtype != np.uint8
        or len(labels) == 0
        or labels.max() >= len(DIGITS)
    ):
        raise ValueError("Invalid digit snapshot")
    X = pixels.astype(np.float32) / 255
    return (X if flat else X.reshape(-1, 28, 28, 1)), labels.astype(np.int64)
