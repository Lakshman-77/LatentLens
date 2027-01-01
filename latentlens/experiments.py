import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .autoencoder import gaussian_corrupt
from .data import DIGITS, load_split
from .pipeline import Config, Pipeline
from .report import write_report


def configurations(models, dims, architectures, optimizers, **settings):
    for model in models:
        widths = dims if model not in ("dense", "cnn") else (64,)
        layouts = architectures if model != "cnn" else (1,)
        for dim, arch, opt in product(widths, layouts, optimizers):
            yield Config(
                model=model, dim=dim, architecture=arch, optimizer=opt, **settings
            )


def evaluate(pipeline, X, y, noise, seed, *, inputs=None):
    if inputs is None:
        inputs = gaussian_corrupt(np.random.default_rng(seed), noise)(X) if noise else X
    pipeline.predict_proba(inputs[:32])
    start = perf_counter()
    probs = pipeline.predict_proba(inputs)
    elapsed = perf_counter() - start
    if not np.isfinite(probs).all():
        raise FloatingPointError("Nonfinite predictions")
    pred = probs.argmax(1)
    cm = np.zeros((len(DIGITS), len(DIGITS)), int)
    np.add.at(cm, (y, pred), 1)
    mse = None
    if pipeline.config.model not in ("dense", "cnn"):
        mse = float(np.mean((pipeline.reconstruct(inputs) - X) ** 2))
    return dict(
        noise=noise,
        accuracy=float(np.mean(pred == y)),
        log_loss=float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean()),
        us_per_image=elapsed * 1e6 / len(y),
        mse=mse,
        confusion=cm.tolist(),
    )


def display(rows):
    print(
        f"{'ID':>3} {'Model':<6} {'Dim':>4} {'Arch':>4} {'Optimizer':<9} {'Noise':>6} {'Accuracy':>9} {'Loss':>7} {'MSE':>8} {'Fit(s)':>7} {'us/img':>8} {'KiB':>6}"
    )
    for r in rows:
        mse = "-" if r["mse"] is None else f"{r['mse']:.5f}"
        print(
            f"{r['id']:3} {r['model']:<6} {r['dim']:>4} {r['arch']:>4} {r['optimizer']:<9} {r['noise']:6.1%} {r['accuracy']:9.2%} {r['log_loss']:7.4f} {mse:>8} {r['fit_s']:7.2f} {r['us_per_image']:8.2f} {r['bytes']/1024:6.0f}"
        )


def run(data, configs, levels, out):
    X, y = load_split(data, "train")
    val, labels = load_split(data, "val")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    configs = list(configs)
    for i, c in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {c.model} / {c.optimizer}", flush=True)
        start = perf_counter()
        p = Pipeline(c).fit(X, y, val)
        seconds = perf_counter() - start
        path = out / f"{i:03d}-{c.model}.npz"
        p.save(path)
        p = Pipeline.load(path)
        for level in levels:
            rows.append(
                dict(
                    id=i,
                    model=c.model,
                    dim=p.width if c.model != "cnn" else "-",
                    arch=c.architecture if c.model != "cnn" else "-",
                    optimizer=c.optimizer,
                    fit_s=seconds,
                    bytes=path.stat().st_size,
                    checkpoint=path.name,
                    **evaluate(p, val, labels, level, c.seed + 1000),
                )
            )
        record = dict(
            config=asdict(c),
            history=p.history,
            train_count=len(X),
            validation_count=len(val),
            digits=DIGITS,
            results=rows[-len(levels) :],
        )
        path.with_suffix(".json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        with (out / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_report(out)
    display(rows)
    print(f"Validation results and models saved in {out}")
    return rows
