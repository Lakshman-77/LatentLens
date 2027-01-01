import numpy as np


def conv_forward_batch_reference(X, W, b, stride=1):
    N, H, width, C = X.shape
    F, _, kh, kw = W.shape

    H_out = (H - kh) // stride + 1
    W_out = (width - kw) // stride + 1
    output = np.zeros((N, H_out, W_out, F), dtype=np.float32)

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    patch = X[
                        n, i * stride : i * stride + kh, j * stride : j * stride + kw, :
                    ]
                    output[n, i, j, f] = np.sum(patch * W[f].transpose(1, 2, 0)) + b[f]

    return output


def conv_backward_batch_reference(d_out, X, W, stride=1):
    N, H, width, C = X.shape
    F, _, kh, kw = W.shape
    H_out, W_out = d_out.shape[1:3]

    d_X = np.zeros_like(X, dtype=np.float32)
    d_W = np.zeros_like(W, dtype=np.float32)
    d_b = np.zeros(F, dtype=np.float32)

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    g = d_out[n, i, j, f]
                    row, col = i * stride, j * stride
                    patch = X[n, row : row + kh, col : col + kw, :]

                    d_W[f] += g * patch.transpose(2, 0, 1)
                    d_X[n, row : row + kh, col : col + kw, :] += g * W[f].transpose(
                        1, 2, 0
                    )
                    d_b[f] += g

    return d_X, d_W, d_b
