"""Create a pixel-only training and validation snapshot from the source ZIP."""

import argparse
from pathlib import Path

import numpy as np
from latentlens.data import load_split_from_zip


def prepare(source, out):
    arrays = {}
    for split in ("train", "val"):
        X, y = load_split_from_zip(source, split)
        pixels = np.rint(X * 255).astype(np.uint8)
        np.testing.assert_array_equal(pixels.astype(np.float32) / 255, X)
        arrays[split] = pixels
        arrays[split + "_labels"] = y.astype(np.uint8)
    with out.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
