import numpy as np
from .dense import cross_entropy, one_hot
from .optimizers import OPTIMIZERS, initialize_optimizer_state, batch_iterator


# Match the lab's update schedules unless a mini-batch size is supplied.
def train_classifier(
    model, X, y, *, optimizer="adam", epochs=5, batch_size=None, lr=0.001, seed=42
):
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer}")
    if optimizer == "batch" and batch_size not in (None, len(X)):
        raise ValueError("Batch GD uses the full training set. Omit batch_size.")
    if batch_size is None:
        batch_size = len(X) if optimizer in ("batch", "adagrad", "rmsprop") else 1
    if min(epochs, batch_size, lr, len(X)) <= 0 or not np.isfinite(lr):
        raise ValueError("Training requires positive settings and nonempty data")
    classes = model.biases[-1].size
    if y.shape != (len(X),) or np.any((y < 0) | (y >= classes)):
        raise ValueError("Expected one class index per example")
    update = OPTIMIZERS[optimizer](learning_rate=lr)
    initialize_optimizer_state(update, model.copy_parameters())
    targets = one_hot(y, classes)

    def loss():
        return float(cross_entropy(targets, model.predict_proba(X)))

    history = [loss()]
    for epoch in range(1, epochs + 1):
        indices = np.random.default_rng(seed + epoch).permutation(len(X))
        for ids in batch_iterator(indices, batch_size):
            update.step(model, X[ids], y[ids])
        history.append(loss())
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Training diverged. Try a smaller learning rate.")
    return history
