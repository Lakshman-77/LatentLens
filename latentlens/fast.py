"""Specialized kernels for the A5A valid convolutions and 2x2 pooling."""

import numpy as np
from .layers import softmax_forward


def block(X, W, b, training):
    n, h, w, c = X.shape
    f, _, kh, kw = W.shape
    h, w = h - kh + 1, w - kw + 1
    # Pack NHWC patches once for both the forward pass and filter gradients.
    windows = np.lib.stride_tricks.sliding_window_view(X, (kh, kw), axis=(1, 2))
    cols = np.ascontiguousarray(windows.transpose(0, 1, 2, 4, 5, 3)).reshape(
        n * h * w, -1
    )
    filters = W.transpose(0, 2, 3, 1).reshape(f, -1)
    z = (cols @ filters.T).reshape(n, h, w, f)
    z += b
    # ReLU commutes with max. Inference needs neither indices nor a gradient cache.
    a, b0 = z[:, ::2, ::2], z[:, ::2, 1::2]
    d, e = z[:, 1::2, ::2], z[:, 1::2, 1::2]
    top, bottom = np.maximum(a, b0), np.maximum(d, e)
    pooled = np.maximum(top, bottom)
    np.maximum(pooled, 0, out=pooled)
    if not training:
        return pooled, None
    # Strict comparisons preserve the notebook's first-winner rule for tied maxima.
    idx = np.where(
        bottom > top, 2 + (e > d).astype(np.uint8), (b0 > a).astype(np.uint8)
    )
    return pooled, (cols, filters, idx, pooled, X.shape, W.shape)


def backward_block(delta, cache, need_input):
    cols, filters, idx, pooled, shape, kernel = cache
    f, c, kh, kw = kernel
    n, h, w, _ = pooled.shape
    dz = np.empty((n, 2 * h, 2 * w, f), np.float32)
    active = delta * (pooled > 0)
    for k in range(4):
        dz[:, k // 2 :: 2, k % 2 :: 2] = active * (idx == k)
    flat = dz.reshape(-1, f)
    dw = (flat.T @ cols).reshape(f, kh, kw, c).transpose(0, 3, 1, 2)
    db = flat.sum(0)
    if not need_input:
        return None, dw, db
    patches = (flat @ filters).reshape(n, 2 * h, 2 * w, kh, kw, c)
    dx = np.zeros(shape, np.float32)
    for i in range(kh):
        for j in range(kw):
            dx[:, i : i + 2 * h, j : j + 2 * w] += patches[:, :, :, i, j]
    return dx, dw, db


def forward(X, weights, biases, training=True):
    pool1, first = block(X, weights[0], biases[0], training)
    pool2, second = block(pool1, weights[1], biases[1], training)
    flattened = pool2.reshape(len(X), -1)
    fc1_pre = flattened @ weights[2] + biases[2]
    fc1 = np.maximum(fc1_pre, 0)
    probabilities = softmax_forward(fc1 @ weights[3] + biases[3])
    if not training:
        return probabilities, None
    return probabilities, dict(
        first=first,
        second=second,
        flattened=flattened,
        fc1_pre=fc1_pre,
        fc1=fc1,
        probabilities=probabilities,
    )
