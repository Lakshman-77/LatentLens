"""DL5B receptive fields, activations and confusion analysis for the A5A digit network."""

import numpy as np

from .cnn import cnn_forward
from .data import DIGITS
from .pca import pca_fit, pca_project

LAYERS = (("conv1", 5, 1), ("pool1", 2, 2), ("conv2", 5, 1), ("pool2", 2, 2))


def receptive_field(target_layer):
    r, j, start = 1, 1, 0.5
    for name, k, s in LAYERS:
        r += (k - 1) * j
        start += (k - 1) / 2 * j
        j *= s
        if name == target_layer:
            return r, j, start
    raise ValueError(target_layer)


def neuron_box(rf, jump, start, i, j):
    cy, cx = start + i * jump, start + j * jump
    return (
        int(max(0, round(cx - rf / 2))),
        int(max(0, round(cy - rf / 2))),
        int(min(28, round(cx + rf / 2))),
        int(min(28, round(cy + rf / 2))),
    )


def confusion_facts(y, pred):
    cm = np.zeros((len(DIGITS), len(DIGITS)), int)
    np.add.at(cm, (y, pred), 1)
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.unravel_index(off.argmax(), off.shape) if off.sum() else None
    return dict(
        counts=cm.tolist(),
        rates=cmn.tolist(),
        errors=int(off.sum()),
        most_common=list(map(int, top)) if top else None,
    )


def representation(p, X):
    if p.config.model == "dense":
        return p.classifier.forward(X)[0][-2]
    if p.config.model == "cnn":
        m = p.classifier
        return np.concatenate(
            [
                cnn_forward(batch.reshape(-1, 28, 28, 1), m.weights, m.biases)[1]["fc1"]
                for batch in np.array_split(X, 5)
            ]
        )
    return p.transform(X)


# The projection is for display only. It never changes a classifier's inputs.
def projection(p, X, y, tsne=False):
    codes = representation(p, X)
    mu, lam, Q = pca_fit(codes)
    basis = Q[:, :2]
    points = pca_project(codes, mu, Q, min(2, Q.shape[1]))
    pred = p.predict(X)
    return dict(
        mean=mu.tolist(),
        tsne=tsne_projection(codes) if tsne else None,
        basis=np.pad(basis, ((0, 0), (0, 2 - basis.shape[1]))).tolist(),
        points=np.pad(points, ((0, 0), (0, 2 - points.shape[1]))).tolist(),
        variance=float(lam[:2].sum() / max(lam.sum(), 1e-12)),
        prediction=pred.tolist(),
        **confusion_facts(y, pred)
    )


def atlas(X, y):
    rng = np.random.default_rng(42)
    ids = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == i), min(100, (y == i).sum()), replace=False)
            for i in range(len(DIGITS))
        ]
    )
    return X[ids], y[ids]


def tsne_projection(codes):
    from sklearn.manifold import TSNE
    from scipy.spatial.distance import cdist

    distances = cdist(codes, codes)
    return (
        TSNE(
            metric="precomputed",
            init="random",
            random_state=42,
            perplexity=min(30, len(codes) - 1),
        )
        .fit_transform(distances)
        .tolist()
    )
