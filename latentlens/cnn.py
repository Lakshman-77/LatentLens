from . import fast
import numpy as np
from .layers import (
    conv_forward_batch,
    conv_backward_batch,
    max_pool_forward,
    max_pool_backward,
    relu_forward,
    softmax_forward,
)
from .optimizers import zero_like_parameters


def kaiming_init(rng, shape, fan_in):
    std = np.sqrt(2.0 / fan_in)
    return rng.standard_normal(shape).astype(np.float32) * np.float32(std)


# Xavier initialization for fully connected weights
def xavier_init(rng, fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


def cnn_forward(X, weights, biases):
    W_conv1, W_conv2, W_fc1, W_fc2 = weights
    b_conv1, b_conv2, b_fc1, b_fc2 = biases
    # Convolution 1 -> ReLU -> Max Pool
    conv1 = conv_forward_batch(X, W_conv1, b_conv1)
    relu1 = relu_forward(conv1)
    pool1, pool1_argmax = max_pool_forward(relu1)

    # Convolution 2 -> ReLU -> Max Pool
    conv2 = conv_forward_batch(pool1, W_conv2, b_conv2)
    relu2 = relu_forward(conv2)
    pool2, pool2_argmax = max_pool_forward(relu2)

    # Flatten
    flattened = pool2.reshape(pool2.shape[0], -1)

    # Fully connected hidden layer -> ReLU
    fc1_pre = flattened @ W_fc1 + b_fc1
    fc1 = relu_forward(fc1_pre)

    # Output layer -> Softmax
    logits = fc1 @ W_fc2 + b_fc2
    probabilities = softmax_forward(logits)

    cache = {
        "X": X,
        "conv1": conv1,
        "relu1": relu1,
        "pool1": pool1,
        "pool1_argmax": pool1_argmax,
        "conv2": conv2,
        "relu2": relu2,
        "pool2": pool2,
        "pool2_argmax": pool2_argmax,
        "flattened": flattened,
        "fc1_pre": fc1_pre,
        "fc1": fc1,
        "logits": logits,
        "probabilities": probabilities,
    }

    return probabilities, cache


def cross_entropy_loss(probabilities, y):
    """
    probabilities: (N, number of classes)
    y: integer class indices, shape (N,)
    """
    N = len(y)
    eps = 1e-12
    correct_class_probs = probabilities[np.arange(N), y]
    return -np.mean(np.log(np.clip(correct_class_probs, eps, 1.0)))


def fully_connected_backward(cache, y, W_fc1, W_fc2):
    """
    Computes gradients for the output and hidden fully connected layers.
    Uses softmax + cross-entropy gradient.
    """
    probabilities = cache["probabilities"]
    flattened = cache["flattened"]
    fc1_pre = cache["fc1_pre"]
    fc1 = cache["fc1"]

    N = len(y)

    # dL/d(logits) for softmax + cross-entropy
    d_logits = probabilities.copy()
    d_logits[np.arange(N), y] -= 1.0
    d_logits /= N

    # Output layer gradients
    dW_fc2 = fc1.T @ d_logits
    db_fc2 = np.sum(d_logits, axis=0)

    # Backpropagate through output weights and hidden ReLU
    d_fc1 = d_logits @ W_fc2.T
    d_fc1_pre = d_fc1 * (fc1_pre > 0)

    # Hidden layer gradients
    dW_fc1 = flattened.T @ d_fc1_pre
    db_fc1 = np.sum(d_fc1_pre, axis=0)

    # Gradient entering the flattened convolutional output
    d_flattened = d_fc1_pre @ W_fc1.T

    gradients = {"W_fc1": dW_fc1, "b_fc1": db_fc1, "W_fc2": dW_fc2, "b_fc2": db_fc2}

    return gradients, d_flattened


def cnn_backward(cache, y, weights):
    W_conv1, W_conv2, W_fc1, W_fc2 = weights
    # Fully connected gradients
    gradients, d_flattened = fully_connected_backward(cache, y, W_fc1, W_fc2)

    # Flatten backward
    d_pool2 = d_flattened.reshape(cache["pool2"].shape)

    # Pool 2 backward -> ReLU 2 backward -> Conv 2 backward
    d_relu2 = max_pool_backward(d_pool2, cache["pool2_argmax"], cache["relu2"].shape)
    d_conv2 = d_relu2 * (cache["conv2"] > 0)

    d_pool1, dW_conv2, db_conv2 = conv_backward_batch(d_conv2, cache["pool1"], W_conv2)

    # Pool 1 backward -> ReLU 1 backward -> Conv 1 backward
    d_relu1 = max_pool_backward(d_pool1, cache["pool1_argmax"], cache["relu1"].shape)
    d_conv1 = d_relu1 * (cache["conv1"] > 0)

    _, dW_conv1, db_conv1 = conv_backward_batch(d_conv1, cache["X"], W_conv1)

    gradients.update(
        {
            "W_conv1": dW_conv1,
            "b_conv1": db_conv1,
            "W_conv2": dW_conv2,
            "b_conv2": db_conv2,
        }
    )

    return gradients


class Phase2CNN:
    """A5A network with the same optimizer interface as the dense classifier."""

    forward = staticmethod(cnn_forward)
    backward = staticmethod(cnn_backward)
    names = ("conv1", "conv2", "fc1", "fc2")

    def __init__(self, rng, filters=(6, 16), hidden=64, classes=5):
        a, b = filters
        self.weights = [
            kaiming_init(rng, (a, 1, 5, 5), 25),
            kaiming_init(rng, (b, a, 5, 5), 25 * a),
            xavier_init(rng, 16 * b, hidden),
            xavier_init(rng, hidden, classes),
        ]
        self.biases = [np.zeros(n, np.float32) for n in (a, b, hidden, classes)]

    def copy_parameters(self):
        return {
            "weights": [w.copy() for w in self.weights],
            "biases": [b.copy() for b in self.biases],
        }

    def predict_proba(self, X):
        return np.concatenate(
            [
                cnn_forward(
                    X[i : i + 128].reshape(-1, 28, 28, 1), self.weights, self.biases
                )[0]
                for i in range(0, len(X), 128)
            ]
        )

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    # Accumulate large batches without holding the entire convolution cache in memory.
    def loss_and_gradients(self, X, y, parameters=None):
        params = parameters or {"weights": self.weights, "biases": self.biases}
        grads = zero_like_parameters(params)
        loss = 0.0
        for start in range(0, len(X), 128):
            labels = y[start : start + 128]
            fraction = len(labels) / len(y)
            probs, cache = self.forward(
                X[start : start + 128].reshape(-1, 28, 28, 1),
                params["weights"],
                params["biases"],
            )
            loss += fraction * cross_entropy_loss(probs, labels)
            delta = self.backward(cache, labels, params["weights"])
            for i, name in enumerate(self.names):
                grads["weights"][i] += fraction * delta["W_" + name]
                grads["biases"][i] += fraction * delta["b_" + name]
        return loss, grads


class CNN(Phase2CNN):
    forward = staticmethod(fast.forward)

    @staticmethod
    def backward(cache, y, weights):
        gradients, delta = fully_connected_backward(cache, y, *weights[2:])
        delta = delta.reshape(cache["second"][3].shape)
        delta, dw2, db2 = fast.backward_block(delta, cache["second"], True)
        _, dw1, db1 = fast.backward_block(delta, cache["first"], False)
        gradients.update(W_conv1=dw1, b_conv1=db1, W_conv2=dw2, b_conv2=db2)
        return gradients

    def predict_proba(self, X):
        return np.concatenate(
            [
                self.forward(
                    X[i : i + 128].reshape(-1, 28, 28, 1),
                    self.weights,
                    self.biases,
                    False,
                )[0]
                for i in range(0, len(X), 128)
            ]
        )
