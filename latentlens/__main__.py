import argparse
import sys
from pathlib import Path

import numpy as np
from . import FCNN, train_classifier
from .data import DEFAULT_DATA, load_split, DIGITS
from .optimizers import OPTIMIZERS

from .pipeline import ARCHITECTURES
from .commands import command


def main():
    if sys.argv[1:2] == ["dashboard"]:
        from .dashboard import main as dashboard

        return dashboard(sys.argv[2:])
    if sys.argv[1:2] == ["robustness"]:
        from .robustness import main as robustness

        return robustness(sys.argv[2:])
    if sys.argv[1:2] == ["benchmark"]:
        from .bench import main as benchmark

        return benchmark(sys.argv[2:])
    if sys.argv[1:2] in (["compare"], ["evaluate"]):
        return command(sys.argv[1:])
    parser = argparse.ArgumentParser(
        epilog="Commands: dashboard, compare, evaluate, benchmark, robustness. Use python -m latentlens COMMAND --help for settings.",
        description="Train a dense digit classifier and evaluate on validation images.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--architecture", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Defaults to 128 or full training set for batch GD",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing digit archive: {args.data}")
    if args.batch_size is None and args.optimizer != "batch":
        args.batch_size = 128
    try:
        X, y = load_split(args.data, "train")
        Xval, yval = load_split(args.data, "val")
        model = FCNN(
            ARCHITECTURES[args.architecture - 1],
            np.random.default_rng(args.seed),
            input_dim=X.shape[1],
            output_dim=len(DIGITS),
        )
        print(
            f"Training on {len(X):,} images with {args.optimizer} for {args.epochs} epochs"
        )
        history = train_classifier(
            model,
            X,
            y,
            optimizer=args.optimizer,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
    except (ValueError, FloatingPointError) as error:
        parser.error(str(error))
    print(f"Training loss: {history[0]:.5f} -> {history[-1]:.5f}")
    correct = int((model.predict(Xval) == yval).sum())
    print(f"Validation accuracy: {correct/len(yval):.2%} ({correct}/{len(yval)})")


if __name__ == "__main__":
    main()
