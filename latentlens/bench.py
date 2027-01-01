"""Matched CPU measurements for the original and optimized A5A networks."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from .cnn import Phase2CNN
from .data import DEFAULT_DATA, load_split
from .optimizers import SGDOptimizer
from .pipeline import Pipeline


class TorchCNN:
    def __init__(self, source):
        import torch

        self.t = torch
        self.weights = [torch.nn.Parameter(torch.tensor(w)) for w in source.weights]
        self.biases = [torch.nn.Parameter(torch.tensor(b)) for b in source.biases]
        self.parameters = self.weights + self.biases

    def logits(self, x):
        f = self.t.nn.functional
        x = x.reshape(-1, 1, 28, 28)
        for i in range(2):
            x = f.max_pool2d(f.relu(f.conv2d(x, self.weights[i], self.biases[i])), 2)
        x = x.permute(0, 2, 3, 1).reshape(len(x), -1)
        hidden = f.relu(x @ self.weights[2] + self.biases[2])
        return hidden @ self.weights[3] + self.biases[3]

    def predict(self, x):
        with self.t.inference_mode():
            return self.logits(x).softmax(1)

    def backward(self, x, y):
        for p in self.parameters:
            p.grad = None
        loss = self.t.nn.functional.cross_entropy(self.logits(x), y)
        loss.backward()
        return loss

    def step(self, x, y, lr):
        self.backward(x, y)
        with self.t.no_grad():
            for p in self.parameters:
                p.add_(p.grad, alpha=-lr)


def check(source, old, torch_model, X, y):
    t = torch_model.t
    p = source.predict_proba(X)
    loss, grads = source.loss_and_gradients(X, y)
    old_loss, old_grads = old.loss_and_gradients(X, y)
    tx, ty = t.from_numpy(X), t.from_numpy(y)
    tloss = torch_model.backward(tx, ty).item()

    def compare(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
        return float(np.max(np.abs(np.asarray(a) - b)))

    arrays = grads["weights"] + grads["biases"]
    result = {}
    for name, probs, value, other in [
        (
            "phase2",
            old.predict_proba(X),
            old_loss,
            old_grads["weights"] + old_grads["biases"],
        ),
        (
            "torch",
            torch_model.predict(tx).numpy(),
            tloss,
            [v.grad.numpy() for v in torch_model.parameters],
        ),
    ]:
        result[name] = dict(
            probability_error=compare(p, probs),
            loss_error=compare(loss, value),
            gradient_error=max(compare(a, b) for a, b in zip(arrays, other)),
        )
    return result


def timings(actions, repeats):
    samples = {key: [] for key in actions}
    keys = list(actions)
    for _ in range(3):
        for fn in actions.values():
            fn()
    for i in range(repeats):
        k = i % len(keys)
        for name in keys[k:] + keys[:k]:
            start = perf_counter_ns()
            actions[name]()
            samples[name].append((perf_counter_ns() - start) / 1e6)
    return samples


def benchmark(args):
    import torch

    torch.set_num_threads(1)
    measure(args, torch)


def measure(args, torch):
    p = Pipeline.load(args.checkpoint)
    if p.config.model != "cnn":
        raise ValueError("Expected a CNN checkpoint")
    X, y = load_split(args.data, "train")
    val, labels = load_split(args.data, "val")
    ids = np.random.default_rng(args.seed).permutation(len(X))
    X, y = X[ids], y[ids]
    original = p.classifier

    def models():
        old = Phase2CNN(np.random.default_rng(0))
        old.weights, old.biases = [a.copy() for a in original.weights], [
            a.copy() for a in original.biases
        ]
        return old, Pipeline.load(args.checkpoint).classifier, TorchCNN(original)

    old, fast, ref = models()
    errors = check(fast, old, ref, X[:64], y[:64])
    probs = fast.predict_proba(val)
    pred = probs.argmax(1)
    validation = {"count": len(val), "accuracy": float(np.mean(pred == labels))}
    for key, other in [
        ("phase2", old.predict_proba(val)),
        (
            "torch",
            np.concatenate(
                [
                    ref.predict(torch.from_numpy(batch)).numpy()
                    for batch in np.array_split(val, 30)
                ]
            ),
        ),
    ]:
        validation[key + "_agreement"] = float(np.mean(other.argmax(1) == pred))
        validation[key + "_accuracy"] = float(np.mean(other.argmax(1) == labels))
        validation[key + "_max_error"] = float(np.max(np.abs(probs - other)))
    print(validation, errors, flush=True)
    rows = []
    for size in args.batches:
        x, target = X[:size], y[:size]
        tx, ty = torch.from_numpy(x), torch.from_numpy(target)
        old, fast, ref = models()
        sgd = SGDOptimizer(0.001)
        for mode, actions in [
            (
                "inference",
                dict(
                    phase2=lambda: old.predict_proba(x),
                    numpy=lambda: fast.predict_proba(x),
                    torch=lambda: ref.predict(tx),
                ),
            ),
            (
                "sgd_step",
                dict(
                    phase2=lambda: sgd.step(old, x, target),
                    numpy=lambda: sgd.step(fast, x, target),
                    torch=lambda: ref.step(tx, ty, 0.001),
                ),
            ),
        ]:
            raw = timings(actions, args.repeats)
            for name, times in raw.items():
                median = float(np.median(times))
                row = dict(
                    batch=size,
                    operation=mode,
                    engine=name,
                    median_ms=median,
                    p95_ms=float(np.percentile(times, 95)),
                    images_s=1000 * size / median,
                    speedup_vs_phase2=float(np.median(raw["phase2"]) / median),
                )
                print(
                    size,
                    mode,
                    name,
                    round(median, 4),
                    "ms",
                    round(row["speedup_vs_phase2"], 2),
                    "x",
                    flush=True,
                )
                rows.append(dict(**row, samples_ms=times))
    report = dict(
        cpu=platform.machine(),
        platform=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        checkpoint=args.checkpoint.name,
        threads=1,
        warmups=3,
        repeats=args.repeats,
        seed=args.seed,
        validation=validation,
        checks=errors,
        results=rows,
    )
    save(args.out, report, rows)


def save(out, report, rows):
    out.mkdir(exist_ok=False, parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from .analysis_report import write

    write(out, report)
    print("Saved", out)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32, 128])
    opts = parser.parse_args(argv)
    if (
        opts.out.exists()
        or opts.repeats < 3
        or not all(1 <= b <= 128 for b in opts.batches)
    ):
        parser.error(
            "Use a new output directory, at least 3 repeats and batch sizes 1–128"
        )
    # BLAS reads these settings at import, before the package entry point runs.
    import os, sys

    limits = dict.fromkeys(
        [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ],
        "1",
    )
    if any(os.getenv(k) != v for k, v in limits.items()):
        os.execve(
            sys.executable,
            [sys.executable, "-m", "latentlens", "benchmark", *argv],
            {**os.environ, **limits},
        )
    try:
        benchmark(opts)
    except ImportError as exc:
        parser.error(
            f"{exc}. Install the benchmark extra with pip install -e '.[benchmark]'"
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
