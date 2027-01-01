"""Check tracked inputs and reproduce six clean validation scores from saved weights."""

import hashlib
import json
from pathlib import Path
import numpy as np
from latentlens.data import load_split
from latentlens import Pipeline

ROOT = Path("reference")


def verify():
    manifest = json.loads((ROOT / "sha256.json").read_text())
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    X, y = load_split(ROOT / "digits.npz", "val")
    report = json.loads((ROOT / "robustness/report.json").read_text())
    scores = {
        row["model"].split("-", 1)[1]: row["accuracy"]
        for row in report["results"]
        if row["kind"] == "gaussian" and row["probability"] == 0
    }
    checkpoints = sorted((ROOT / "models").glob("*.npz"))
    if len(checkpoints) != 6 or len(scores) != 6:
        raise ValueError("Expected six reference models")
    for path in checkpoints:
        p = Pipeline.load(path)
        correct = int(np.sum(p.predict(X) == y))
        expected = round(len(y) * scores[path.stem])
        print(f"{path.stem:12} {correct}/{len(y)}  {correct/len(y):.2%}")
        if correct != expected:
            raise ValueError(f"{path.name}: expected {expected} correct predictions")


if __name__ == "__main__":
    verify()
