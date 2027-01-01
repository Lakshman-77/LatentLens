import numpy as np


def act(name, a):
    if name == "linear":
        return a
    if name == "tanh":
        return np.tanh(a)
    if name == "softmax":
        e = np.exp(a - a.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


def dact(name, f):
    if name == "linear":
        return 1.0
    if name == "tanh":
        return 1.0 - f**2


class MLP:
    """Layers: input(linear) -> ... -> output. sizes=[d0,...,dL]; acts has one entry per weight layer."""

    def __init__(self, sizes, acts, rng, bottleneck=None):
        if len(acts) != len(sizes) - 1 or not acts or min(sizes) < 1:
            raise ValueError("Expected one activation per layer and positive widths")
        if any(a not in ("linear", "tanh") for a in acts[:-1]) or acts[-1] not in (
            "linear",
            "softmax",
        ):
            raise ValueError(
                "Use linear or tanh hidden layers and linear or softmax output"
            )
        self.sizes, self.acts, self.bottleneck = sizes, acts, bottleneck
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            lim = np.sqrt(6.0) / np.sqrt(n_in + n_out)
            self.W.append(rng.uniform(-lim, lim, (n_in, n_out)).astype(np.float32))
            self.b.append(np.zeros(n_out, np.float32))
        self.reset_adam()

    def reset_adam(self):
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X):
        A = [X]
        for W, b, a in zip(self.W, self.b, self.acts):
            A.append(act(a, A[-1] @ W + b))
        return A

    def loss_and_grads(self, X, T, loss):
        if (loss, self.acts[-1]) not in (("mse", "linear"), ("ce", "softmax")):
            raise ValueError("Pair mse with linear output or ce with softmax")
        A = self.forward(X)
        B = X.shape[0]
        out = A[-1]
        if loss == "mse":
            L = float(((out - T) ** 2).sum() / B)
            delta = 2.0 * (out - T) / B
        else:
            L = float(-np.log(out[np.arange(B), T] + 1e-12).mean())
            delta = out.copy()
            delta[np.arange(B), T] -= 1.0
            delta /= B
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = A[l].T @ delta
            gb[l] = delta.sum(0)
            if l > 0:
                delta = (delta @ self.W[l].T) * dact(self.acts[l - 1], A[l])
        return L, gW, gb

    def adam_step(self, gW, gb, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        c1, c2 = 1 - b1**self.t, 1 - b2**self.t
        for P, G, M, V in (
            (self.W, gW, self.mW, self.vW),
            (self.b, gb, self.mb, self.vb),
        ):
            for i in range(len(P)):
                M[i] = b1 * M[i] + (1 - b1) * G[i]
                V[i] = b2 * V[i] + (1 - b2) * G[i] ** 2
                P[i] -= lr * (M[i] / c1) / (np.sqrt(V[i] / c2) + eps)

    def fit(
        self,
        X,
        T,
        loss,
        batch,
        lr,
        rng,
        *,
        corrupt=None,
        log_every=0,
        tag="",
        X_val,
        T_val,
        patience=10,
        min_delta=1e-5,
        max_epochs=100,
    ):
        if min(len(X), len(X_val), batch, max_epochs, patience, lr) <= 0:
            raise ValueError(
                "Training requires nonempty data and positive training settings"
            )
        if len(X) != len(T) or len(X_val) != len(T_val):
            raise ValueError("Inputs and targets must have matching lengths")
        self.reset_adam()
        N = X.shape[0]
        hist = []
        val_hist = []

        best_val_loss = float("inf")
        best_weights = None
        best_biases = None
        best_epoch = 0
        wait = 0

        for ep in range(1, max_epochs + 1):
            idx = rng.permutation(N)
            total_loss = 0.0

            for s in range(0, N, batch):
                j = idx[s : s + batch]
                Xin = corrupt(X[j]) if corrupt is not None else X[j]

                L, gW, gb = self.loss_and_grads(Xin, T[j], loss)
                self.adam_step(gW, gb, lr)
                total_loss += L * len(j)

            train_loss = total_loss / N
            hist.append(train_loss)

            val_loss, _, _ = self.loss_and_grads(X_val, T_val, loss)
            val_hist.append(val_loss)

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_weights = [w.copy() for w in self.W]
                best_biases = [b.copy() for b in self.b]
                best_epoch = ep
                wait = 0
            else:
                wait += 1

            if log_every and (ep == 1 or ep % log_every == 0):
                print(
                    f"{tag} epoch {ep} | "
                    f"train loss={train_loss:.6f} | "
                    f"val loss={val_loss:.6f}"
                )

            if wait >= patience:
                break

        if best_weights is None:
            raise RuntimeError("No best model weights were saved.")

        self.W = best_weights
        self.b = best_biases
        self.best_epoch = best_epoch
        self.best_val_loss = best_val_loss
        self.val_history = val_hist

        return hist

    def encode(self, X):
        if self.bottleneck is None:
            raise ValueError("No bottleneck configured")
        for i in range(self.bottleneck + 1):
            X = act(self.acts[i], X @ self.W[i] + self.b[i])
        return X

    def reconstruct(self, X):
        return self.forward(X)[-1]

    def predict(self, X):
        return self.forward(X)[-1].argmax(1)


def gaussian_corrupt(rng, q):
    if not 0 <= q <= 1:
        raise ValueError("Noise probability must be in [0,1]")

    def f(X):
        mask = rng.random(X.shape) < q
        return (X + mask * rng.standard_normal(X.shape).astype(np.float32)).astype(
            np.float32
        )

    return f


def build_autoencoder(kind, bottleneck, rng, input_dim=784, hidden=400):
    if kind not in ("1-hidden", "3-hidden"):
        raise ValueError("Expected 1-hidden or 3-hidden")
    if kind == "1-hidden":
        return MLP(
            [input_dim, bottleneck, input_dim], ["linear", "linear"], rng, bottleneck=0
        )

    return MLP(
        [input_dim, hidden, bottleneck, hidden, input_dim],
        ["tanh", "linear", "tanh", "linear"],
        rng,
        bottleneck=1,
    )


def avg_recon_error(model, X, corrupt=None):
    """Average over images of (x^-x)^T(x^-x), computed after training."""
    Xin = corrupt(X) if corrupt is not None else X
    return float(((model.reconstruct(Xin) - X) ** 2).sum(1).mean())
