"""Export saved LatentLens models as a portable, offline playground."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .explain import atlas, projection, LAYERS, receptive_field, neuron_box
from .data import DEFAULT_DATA, DIGITS, load_split
from .pipeline import MODELS, Pipeline


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def export(folder, data, out, tsne=False):
    X, y = load_split(data, "val")
    points, labels = atlas(X, y)
    models = {}
    for path in sorted(folder.glob("*.npz")):
        p = Pipeline.load(path)
        name = p.config.model
        if name in models:
            raise ValueError("Use one checkpoint per model")
        weights = {
            k: dict(shape=a.shape, data=encode(a)) for k, a in p.arrays().items()
        }
        models[name] = dict(
            weights=weights,
            dim=p.width,
            file=path.name,
            space=projection(p, points, labels, tsne),
        )
    if set(models) != set(MODELS):
        raise ValueError(f"Expected one checkpoint each for {', '.join(MODELS)}")
    samples = {d: [encode(x) for x in X[y == i][:16]] for i, d in enumerate(DIGITS)}
    bundle = dict(models=models, samples=samples, digits=DIGITS)
    bundle["atlas"] = dict(
        labels=labels.tolist(),
        images=[
            base64.b64encode(np.rint(x * 255).astype(np.uint8).tobytes()).decode()
            for x in points
        ],
    )
    bundle["fields"] = []
    for name, _, _ in LAYERS:
        rf, jump, start = receptive_field(name)
        side = (28 - rf) // jump + 1
        bundle["fields"].append(
            [
                neuron_box(rf, jump, start, i, j)
                for i in range(side)
                for j in range(side)
            ]
        )
    if folder in (Path("runs/phase2"), Path("reference/models")):
        for key in ("benchmark", "robustness"):
            path = folder.parent / key / "report.json"
            if path.exists():
                report = json.loads(path.read_text())
                report.pop("trials", None)
                bundle[key] = report
    web = Path(__file__).with_name("web")

    def read(name):
        return (web / name).read_text(encoding="utf-8")

    page = (
        read("index.html")
        .replace("<!--INSPECT-->", read("inspect.html"))
        .replace("/*STYLE*/", read("style.css") + read("inspect.css"))
        .replace("/*ENGINE*/", read("engine.js") + read("gradients.js"))
        .replace("/*APP*/", read("app.js") + read("inspect.js"))
    )
    page = page.replace(
        "/*BUNDLE*/",
        json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("reference/models"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("LatentLens.html"))
    parser.add_argument(
        "--tsne", action="store_true", help="Embed t-SNE projections using scikit-learn"
    )
    opts = parser.parse_args(argv)
    if opts.out.suffix.lower() != ".html":
        parser.error("Use an .html output file")
    try:
        export(opts.models, opts.data, opts.out, opts.tsne)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print("Open", opts.out.resolve())
