"""Run reference experiments in a new directory with fixed seeds and one CPU thread."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["train", "robustness", "speed", "all"])
    parser.add_argument("--out", type=Path, default=Path("runs/reproduced"))
    opts = parser.parse_args()
    if opts.out.exists():
        parser.error("Choose a fresh --out directory to keep previous results intact.")
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[key] = "1"

    def run(*args):
        command = [sys.executable, "-m", *map(str, args)]
        print(" ".join(command), flush=True)
        subprocess.run(command, env=env, check=True)

    run("scripts.verify")
    opts.out.mkdir(parents=True)
    data = Path("reference/digits.npz")
    models = sorted(Path("reference/models").glob("*.npz"))
    if opts.experiment in ("speed", "all"):
        run(
            "latentlens",
            "benchmark",
            models[-1],
            "--data",
            data,
            "--seed",
            42,
            "--batches",
            1,
            32,
            128,
            "--repeats",
            40,
            "--out",
            opts.out / "speed",
        )
    if opts.experiment in ("train", "all"):
        run(
            "latentlens",
            "compare",
            "--data",
            data,
            "--models",
            "dense",
            "pca",
            "ae",
            "deep",
            "dae",
            "cnn",
            "--dims",
            64,
            "--architectures",
            1,
            "--optimizers",
            "adam",
            "--seed",
            42,
            "--lr",
            0.001,
            "--batch-size",
            128,
            "--epochs",
            5,
            "--ae-epochs",
            5,
            "--ae-lr",
            0.001,
            "--ae-batch",
            256,
            "--noise",
            0.2,
            "--eval-noise",
            0,
            0.2,
            "--out",
            opts.out / "train",
        )
    if opts.experiment in ("robustness", "all"):
        target = opts.out / "robustness"
        run(
            "latentlens",
            "robustness",
            *models,
            "--data",
            data,
            "--out",
            target,
            "--levels",
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            "--seeds",
            1042,
            1043,
            1044,
        )

        def scores(folder):
            rows = json.loads((folder / "report.json").read_text())["results"]
            return {
                (r["model"], r["kind"], r["probability"]): r["accuracy"] for r in rows
            }

        expected = scores(Path("reference/robustness"))
        actual = scores(target)
        if expected.keys() != actual.keys() or len(actual) != 108:
            raise ValueError("Unexpected robustness grid")
        delta = max(abs(actual[k] - v) for k, v in expected.items())
        print(
            f"Maximum accuracy difference from reference: {delta*100:.5f} percentage points"
        )
        if delta > 1 / 3795:
            raise ValueError(
                "Robustness results differ by more than one image per validation pass"
            )


if __name__ == "__main__":
    main()
