import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from latentlens import FCNN, build_autoencoder, gaussian_corrupt, train_classifier
from latentlens.optimizers import OPTIMIZERS
from latentlens.layers import (
    conv_forward_batch,
    conv_backward_batch,
    max_pool_forward,
    max_pool_backward,
)
from latentlens.data import load_split
from latentlens.pca import pca_fit, pca_project, pca_reconstruct
from .reference import conv_forward_batch_reference, conv_backward_batch_reference


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12)
        self.X = self.rng.normal(size=(16, 4)).astype(np.float32)
        self.y = (self.X[:, 0] > 0).astype(np.int64)

    def classifier(self):
        return FCNN([6], np.random.default_rng(10), 4, 2)

    def test_updates(self):
        for name in OPTIMIZERS:
            with self.subTest(name=name):

                def run():
                    return train_classifier(
                        self.classifier(),
                        self.X,
                        self.y,
                        optimizer=name,
                        epochs=4,
                        lr=0.01,
                    )

                history = run()
                self.assertLess(history[-1], history[0])
                assert_array_equal(history, run())

    def test_dense_gradient(self):
        model = self.classifier()

        def loss():
            return model.loss_and_gradients(self.X, self.y)

        grad = loss()[1]["weights"][0][0, 0]
        W = model.weights[0]
        W[0, 0] += 0.001
        plus = loss()[0]
        W[0, 0] -= 0.002
        minus = loss()[0]
        assert_allclose(grad, (plus - minus) / 0.002, atol=0.0001)

    def test_training_guards(self):
        for opts in (
            dict(epochs=0),
            dict(optimizer="batch", batch_size=3),
            dict(lr=-1),
        ):
            with self.assertRaises(ValueError):
                train_classifier(self.classifier(), self.X, self.y, **opts)

    def test_autoencoders(self):
        for kind in ("1-hidden", "3-hidden"):
            model = build_autoencoder(kind, 2, self.rng, input_dim=4, hidden=8)
            X = self.X
            history = model.fit(
                X,
                X,
                "mse",
                4,
                0.01,
                self.rng,
                X_val=X,
                T_val=X,
                max_epochs=6,
                corrupt=gaussian_corrupt(self.rng, 0.1),
            )
            self.assertLessEqual(len(history), 6)
            self.assertEqual(model.encode(X).shape, (16, 2))
            assert_allclose(model.encode(X), model.forward(X)[model.bottleneck + 1])
            self.assertAlmostEqual(
                model.loss_and_grads(X, X, "mse")[0], min(model.val_history), places=5
            )

    def test_noise(self):
        assert_array_equal(gaussian_corrupt(self.rng, 0)(self.X), self.X)
        with self.assertRaises(ValueError):
            gaussian_corrupt(self.rng, 1.1)

    def test_pca(self):
        mu, values, Q = pca_fit(self.X)
        self.assertTrue(np.all(np.diff(values) <= 0))
        codes = pca_project(self.X, mu, Q, 4)
        assert_allclose(pca_reconstruct(codes, mu, Q), self.X, atol=1e-6)

    def test_conv(self):
        X = self.rng.normal(size=(2, 6, 7, 2)).astype(np.float32)
        W = self.rng.normal(size=(3, 2, 2, 3)).astype(np.float32)
        b = np.zeros(3, np.float32)
        for stride in (1, 2):
            out = conv_forward_batch(X, W, b, stride)
            assert_allclose(
                out, conv_forward_batch_reference(X, W, b, stride), atol=1e-5
            )
            dy = self.rng.normal(size=out.shape).astype(np.float32)
            for actual, expected in zip(
                conv_backward_batch(dy, X, W, stride),
                conv_backward_batch_reference(dy, X, W, stride),
            ):
                assert_allclose(actual, expected, atol=1e-5)

    def test_overlapping_pool(self):
        X = np.zeros((1, 3, 3, 1), np.float32)
        X[0, 1, 1, 0] = 1
        out, idx = max_pool_forward(X, stride=1)
        assert_array_equal(max_pool_backward(out, idx, X.shape, stride=1), 4 * X)

    @unittest.skipUnless(
        Path("reference/digits.npz").exists(), "Local digit archive unavailable"
    )
    def test_validation_images(self):
        X, y = load_split("reference/digits.npz", "val")
        self.assertEqual(X.shape, (3795, 784))
        assert_array_equal(np.bincount(y), [759] * 5)
        self.assertTrue(0 <= X.min() <= X.max() <= 1)
