from dataclasses import asdict, dataclass
import json

import numpy as np

from .autoencoder import build_autoencoder, gaussian_corrupt
from .cnn import CNN
from .data import DIGITS
from .dense import FCNN
from .optimizers import OPTIMIZERS
from .pca import pca_fit, pca_project, pca_reconstruct
from .training import train_classifier

MODELS = ("dense", "pca", "ae", "deep", "dae", "cnn")
ARCHITECTURES = ((128, 64, 32), (256, 128, 64, 32), (256, 128, 64, 32, 16))


@dataclass(frozen=True)
class Config:
    model: str = "dense"
    dim: int = 64
    architecture: int = 1
    optimizer: str = "adam"
    epochs: int = 5
    batch_size: int = 128
    lr: float = 0.001
    seed: int = 42
    ae_epochs: int = 5
    ae_lr: float = 0.001
    ae_batch: int = 256
    noise: float = 0.2
    hidden: int = 400
    filters: tuple = (6, 16)
    cnn_hidden: int = 64

    def __post_init__(self):
        if self.model not in MODELS or self.optimizer not in OPTIMIZERS:
            raise ValueError("Unknown model or optimizer")
        if self.architecture not in (1, 2, 3) or not 1 <= self.dim <= 784:
            raise ValueError("Expected architecture 1–3 and dimension 1–784")
        if not 0 <= self.noise <= 1 or self.seed < 0:
            raise ValueError("Expected noise in [0,1] and a nonnegative seed")
        if (
            len(self.filters) != 2
            or min(
                self.epochs,
                self.ae_epochs,
                self.batch_size,
                self.ae_batch,
                self.hidden,
                self.cnn_hidden,
                *self.filters,
            )
            < 1
        ):
            raise ValueError(
                "Epoch counts, batch sizes and layer widths must be positive"
            )
        if not all(np.isfinite(r) and r > 0 for r in (self.lr, self.ae_lr)):
            raise ValueError("Learning rates must be finite and positive")


class Pipeline:
    def __init__(self, config):
        self.config = c = config
        self.encoder = None
        self.history = {}
        self.width = 784 if c.model in ("dense", "cnn") else c.dim
        rng = np.random.default_rng(c.seed)
        if c.model == "cnn":
            self.classifier = CNN(rng, c.filters, c.cnn_hidden, len(DIGITS))
        else:
            self.classifier = FCNN(
                ARCHITECTURES[c.architecture - 1], rng, self.width, len(DIGITS)
            )
        if c.model in ("ae", "deep", "dae"):
            kind = "3-hidden" if c.model == "deep" else "1-hidden"
            self.encoder = build_autoencoder(
                kind, c.dim, np.random.default_rng(c.seed), hidden=c.hidden
            )
        if c.model == "pca":
            self.mean = np.zeros(784, np.float32)
            self.basis = np.zeros((784, c.dim), np.float32)

    # Fit representations on training images only. Validation selects the encoder epoch.
    def fit(self, X, y, Xval):
        c = self.config
        if c.model == "pca":
            self.mean, _, Q = pca_fit(X)
            self.basis = Q[:, : c.dim].copy()
        if self.encoder is not None:
            rng = np.random.default_rng(c.seed + 1)
            corrupt = (
                gaussian_corrupt(np.random.default_rng(c.seed + 2), c.noise)
                if c.model == "dae"
                else None
            )
            val_input = corrupt(Xval) if corrupt else Xval
            self.history["reconstruction"] = self.encoder.fit(
                X,
                X,
                "mse",
                c.ae_batch,
                c.ae_lr,
                rng,
                X_val=val_input,
                T_val=Xval,
                corrupt=corrupt,
                max_epochs=c.ae_epochs,
            )
            self.history["val_reconstruction"] = self.encoder.val_history
            self.history["best_epoch"] = self.encoder.best_epoch
        self.history["classifier"] = train_classifier(
            self.classifier,
            self.transform(X),
            y,
            optimizer=c.optimizer,
            epochs=c.epochs,
            batch_size=None if c.optimizer == "batch" else c.batch_size,
            lr=c.lr,
            seed=c.seed,
        )
        return self

    def transform(self, X):
        if self.config.model == "pca":
            return pca_project(X, self.mean, self.basis, self.width)
        if self.encoder is not None:
            return self.encoder.encode(X)
        return X

    def reconstruct(self, X):
        if self.config.model == "pca":
            return pca_reconstruct(self.transform(X), self.mean, self.basis)
        if self.encoder is not None:
            return self.encoder.reconstruct(X)
        raise ValueError("This classifier has no decoder")

    def predict_proba(self, X):
        return self.classifier.predict_proba(self.transform(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def arrays(self):
        arrays = {}
        if self.config.model == "pca":
            arrays.update(mean=self.mean, basis=self.basis)
        groups = {"W": self.classifier.weights, "b": self.classifier.biases}
        if self.encoder is not None:
            groups.update(ae_W=self.encoder.W, ae_b=self.encoder.b)
        for key, group in groups.items():
            for i, value in enumerate(group):
                arrays[f"{key}{i}"] = value
        return arrays

    # Store the complete inference path without pickled Python objects.
    def save(self, path):
        meta = {
            "version": 1,
            "digits": DIGITS,
            "config": asdict(self.config),
            "history": self.history,
        }
        np.savez_compressed(
            path, metadata=json.dumps(meta, allow_nan=False), **self.arrays()
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            if meta["version"] != 1 or tuple(meta["digits"]) != DIGITS:
                raise ValueError("Incompatible checkpoint")
            cfg = meta["config"]
            cfg["filters"] = tuple(cfg["filters"])
            pipeline = cls(Config(**cfg))
            pipeline.history = meta["history"]
            for name, target in pipeline.arrays().items():
                value = saved[name]
                if value.shape != target.shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid checkpoint array {name}")
                target[:] = value
            return pipeline
