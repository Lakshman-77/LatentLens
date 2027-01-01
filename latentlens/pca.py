import numpy as np


def pca_fit(X):
    mu = X.mean(0)
    Z = X - mu
    Sigma = Z.T @ Z
    lam, Q = np.linalg.eigh(Sigma)
    order = np.argsort(lam)[::-1]
    return mu, lam[order], Q[:, order]


def pca_project(X, mu, Q, dimensions):
    if not 1 <= dimensions <= Q.shape[1]:
        raise ValueError("Invalid projection width")
    return (X - mu) @ Q[:, :dimensions]


def pca_reconstruct(A, mu, Q):
    return A @ Q[:, : A.shape[1]].T + mu
