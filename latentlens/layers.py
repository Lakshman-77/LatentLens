import numpy as np


def conv_forward_batch(X, W, b, stride=1):
    """
    X: (N, H, W, C)
    W: (F, C, KH, KW)
    b: (F,)
    Returns: (N, H_out, W_out, F)
    """
    N, H, width, C = X.shape
    num_filters, channels, kh, kw = W.shape

    if C != channels:
        raise ValueError("Input channels do not match filter channels.")
    if stride < 1:
        raise ValueError("Stride must be >= 1.")

    H_out = (H - kh) // stride + 1
    W_out = (width - kw) // stride + 1

    if H_out <= 0 or W_out <= 0:
        raise ValueError("Kernel is larger than the input.")

    # Sliding windows: (N, H-kh+1, W-kw+1, C, kh, kw)
    windows = np.lib.stride_tricks.sliding_window_view(X, (kh, kw), axis=(1, 2))

    # Apply stride and rearrange to (N, H_out, W_out, C, kh, kw)
    windows = windows[:, ::stride, ::stride, :, :, :]

    # Correlate each input patch with every filter.
    # Result: (N, H_out, W_out, F)
    output = np.einsum("nhwcij,fcij->nhwf", windows, W, optimize=True)

    output += b.reshape(1, 1, 1, num_filters)
    return output.astype(np.float32, copy=False)


def relu_forward(x):
    return np.maximum(x, 0)


def max_pool_forward(X, pool_size=2, stride=2):
    """
    X: (N, H, W, C)
    Returns pooled tensor and argmax positions for backpropagation.
    """
    N, H, W, C = X.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    windows = np.lib.stride_tricks.sliding_window_view(
        X, (pool_size, pool_size), axis=(1, 2)
    )
    patches = windows[:, ::stride, ::stride].reshape(N, H_out, W_out, C, -1)
    return patches.max(axis=-1), patches.argmax(axis=-1)


def softmax_forward(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def max_pool_backward(d_out, argmax, input_shape, pool_size=2, stride=2):
    N, H, W, C = input_shape
    d_input = np.zeros(input_shape, dtype=np.float32)
    H_out, W_out = d_out.shape[1:3]

    for i in range(pool_size):
        for j in range(pool_size):
            d_input[
                :, i : i + stride * H_out : stride, j : j + stride * W_out : stride, :
            ] += d_out * (argmax == i * pool_size + j)
    return d_input


def conv_backward_batch(d_out, X, W, stride=1):
    """
    d_out: (N, H_out, W_out, F)
    X:     (N, H, W, C)
    W:     (F, C, KH, KW)

    Returns:
        d_X: gradient with respect to input
        d_W: gradient with respect to filters
        d_b: gradient with respect to biases
    """
    N, H, width, C = X.shape
    F, _, kh, kw = W.shape

    # Input windows: (N, H-kh+1, W-kw+1, C, kh, kw)
    windows = np.lib.stride_tricks.sliding_window_view(X, (kh, kw), axis=(1, 2))
    windows = windows[:, ::stride, ::stride, :, :, :]

    # Filter gradients
    d_W = np.einsum("nhwcij,nhwf->fcij", windows, d_out, optimize=True).astype(
        np.float32, copy=False
    )

    # Bias gradients
    d_b = np.sum(d_out, axis=(0, 1, 2)).astype(np.float32)

    # Input gradients: scatter each output gradient through its filter
    d_X = np.zeros_like(X, dtype=np.float32)

    h, w = d_out.shape[1:3]
    for i in range(kh):
        for j in range(kw):
            d_X[:, i : i + h * stride : stride, j : j + w * stride : stride, :] += (
                d_out @ W[:, :, i, j]
            )
    return d_X, d_W, d_b
