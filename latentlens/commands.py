import argparse
from datetime import datetime
from pathlib import Path

from .data import DEFAULT_DATA, load_split
from .experiments import configurations, evaluate, run
from .optimizers import OPTIMIZERS
from .pipeline import MODELS, Pipeline


def compare(parser):
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--dims", nargs="+", type=int, default=[64])
    parser.add_argument(
        "--architectures", nargs="+", type=int, choices=[1, 2, 3], default=[1]
    )
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=["adam"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch GD always uses the full training set",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ae-epochs", type=int, default=5)
    parser.add_argument("--ae-lr", type=float, default=0.001)
    parser.add_argument("--ae-batch", type=int, default=256)
    parser.add_argument(
        "--noise", type=float, default=0.2, help="DAE training noise probability"
    )
    parser.add_argument(
        "--hidden", type=int, default=400, help="Width of deep encoder hidden layers"
    )
    parser.add_argument(
        "--filters", type=int, nargs=2, default=(6, 16), help="CNN filter counts"
    )
    parser.add_argument("--cnn-hidden", type=int, default=64)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        help="New results directory",
    )


def command(args):
    mode = args[0]
    parser = argparse.ArgumentParser(prog=f"python -m latentlens {mode}")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--eval-noise",
        nargs="+",
        type=float,
        default=[0.0],
        help="Pixel corruption probabilities in [0,1]",
    )
    if mode == "compare":
        compare(parser)
    else:
        parser.add_argument("checkpoints", type=Path, nargs="+")
        parser.add_argument("--split", choices=["val", "test"], default="val")
        parser.add_argument("--noise-seed", type=int, default=1042)
    opts = vars(parser.parse_args(args[1:]))
    data = opts.pop("data")
    levels = opts.pop("eval_noise")
    if not all(0 <= n <= 1 for n in levels):
        parser.error("Evaluation noise must be in [0,1]")
    try:
        if mode == "compare":
            out = opts.pop("out")
            if out.exists():
                parser.error(f"Choose a new output directory. {out} already exists.")
            opts["filters"] = tuple(opts["filters"])
            configs = list(configurations(**opts))
            run(data, configs, levels, out)
        else:
            X, y = load_split(data, opts["split"])
            print(f"{opts['split']} ({len(y)} images)")
            for path in opts["checkpoints"]:
                pipeline = Pipeline.load(path)
                for level in levels:
                    r = evaluate(pipeline, X, y, level, opts["noise_seed"])
                    print(
                        f"{path}  noise {level:.1%}  accuracy {r['accuracy']:.2%}  loss {r['log_loss']:.4f}  {r['us_per_image']:.2f} us/image"
                    )
    except (ValueError, OSError, FloatingPointError, KeyError) as exc:
        parser.error(str(exc))
