"""Compare saved digit models on identical, seeded corruption trials."""

from pathlib import Path
import argparse

import numpy as np
from .autoencoder import gaussian_corrupt
from .bench import save
from .data import DEFAULT_DATA, load_split, DIGITS
from .experiments import evaluate
from .pipeline import Pipeline

KINDS = ("gaussian", "salt-pepper", "mask")


def corrupt(X, kind, level, seed):
    if kind not in KINDS or not 0 <= level <= 1:
        raise ValueError("Invalid corruption type or probability")
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return gaussian_corrupt(rng, level)(X)
    mask = rng.random(X.shape) < level
    out = X.copy()
    out[mask] = 0 if kind == "mask" else (rng.random(X.shape) < 0.5)[mask]
    return out


def sweep(models, X, y, kinds, levels, seeds):
    trials = []
    summary = []
    baseline = {key: evaluate(p, X, y, 0, 0) for key, p in models.items()}
    for kind in kinds:
        for level in levels:
            scores = {key: [] for key in models}
            for seed in seeds if level else [None]:
                inputs = corrupt(X, kind, level, seed) if level else X
                for key, p in models.items():
                    r = (
                        evaluate(p, X, y, level, seed, inputs=inputs)
                        if level
                        else baseline[key]
                    )
                    trials.append(dict(model=key, kind=kind, seed=seed, **r))
                    scores[key].append(r["accuracy"])
            for key, values in scores.items():
                avg = float(np.mean(values))
                summary.append(
                    dict(
                        model=key,
                        kind=kind,
                        probability=level,
                        accuracy=avg,
                        sd=float(np.std(values)),
                        drop_pp=100 * (baseline[key]["accuracy"] - avg),
                        worst_accuracy=min(values),
                    )
                )
            print(
                kind,
                level,
                *(f"{k} {np.mean(v):.2%}" for k, v in scores.items()),
                flush=True,
            )
    return summary, trials


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs/robustness"))
    parser.add_argument("--kinds", choices=KINDS, nargs="+", default=KINDS)
    parser.add_argument(
        "--levels", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1042, 1043, 1044])
    args = parser.parse_args(argv)
    if (
        args.out.exists()
        or min(args.seeds) < 0
        or not all(0 <= v <= 1 for v in args.levels)
    ):
        parser.error(
            "Use a new output directory, nonnegative seeds and levels in [0,1]"
        )
    levels = sorted(set([0.0, *args.levels]))
    seeds = sorted(set(args.seeds))
    try:
        X, y = load_split(args.data, "val")
        models = {
            f"{i}-{path.stem}": Pipeline.load(path)
            for i, path in enumerate(args.checkpoints, 1)
        }
        rows, trials = sweep(models, X, y, dict.fromkeys(args.kinds), levels, seeds)
        report = dict(
            validation_count=len(y),
            digits=DIGITS,
            noise_seeds=seeds,
            results=rows,
            trials=trials,
        )
        save(args.out, report, rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
