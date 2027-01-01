from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from latentlens import Pipeline, Config
from latentlens.experiments import configurations, evaluate
from latentlens.pipeline import MODELS
from latentlens.optimizers import OPTIMIZERS


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(8).random((25, 784), dtype=np.float32)
        self.y = np.arange(25) % 5

    def test_round_trip(self):
        with TemporaryDirectory() as folder:
            for name in MODELS:
                with self.subTest(name=name):
                    p = Pipeline(
                        Config(
                            model=name,
                            epochs=1,
                            ae_epochs=1,
                            dim=8,
                            hidden=12,
                            filters=(2, 4),
                            cnn_hidden=8,
                        )
                    )
                    p.fit(self.X[:20], self.y[:20], self.X[20:])
                    path = Path(folder) / "model.npz"
                    p.save(path)
                    q = Pipeline.load(path)
                    self.assertEqual(p.config, q.config)
                    self.assertEqual(p.history, q.history)
                    np.testing.assert_array_equal(
                        p.predict_proba(self.X), q.predict_proba(self.X)
                    )
                    if name not in ("dense", "cnn"):
                        self.assertEqual(p.transform(self.X).shape, (25, 8))
                        np.testing.assert_array_equal(
                            p.reconstruct(self.X), q.reconstruct(self.X)
                        )
                    if name == "pca":
                        np.testing.assert_array_equal(p.mean, self.X[:20].mean(0))

    def test_cnn_optimizers(self):
        for opt in OPTIMIZERS:
            with self.subTest(opt=opt):
                p = Pipeline(
                    Config(model="cnn", optimizer=opt, epochs=1, filters=(2, 4))
                )
                before = p.classifier.weights[0].copy()
                p.fit(self.X[:20], self.y[:20], self.X[20:])
                self.assertTrue(np.any(before != p.classifier.weights[0]))

    def test_cnn_gradient(self):
        model = Pipeline(Config(model="cnn", filters=(2, 4))).classifier
        _, grads = model.loss_and_gradients(self.X, self.y)
        w = model.weights[0]
        index = np.unravel_index(np.abs(grads["weights"][0]).argmax(), w.shape)

        def loss():
            return -np.log(
                model.predict_proba(self.X)[np.arange(len(self.y)), self.y]
            ).mean()

        w[index] += 0.0005
        plus = loss()
        w[index] -= 0.001
        minus = loss()
        self.assertAlmostEqual(
            float(grads["weights"][0][index]),
            float((plus - minus) / 0.001),
            delta=0.003,
        )

    def test_noise_is_repeatable(self):
        p = Pipeline(Config())
        original = self.X.copy()
        a = evaluate(p, self.X, self.y, 0.2, 33)
        b = evaluate(p, self.X, self.y, 0.2, 33)
        self.assertEqual(a["log_loss"], b["log_loss"])
        self.assertEqual(np.sum(a["confusion"]), len(self.y))
        np.testing.assert_array_equal(original, self.X)

    def test_grid_skips_irrelevant_settings(self):
        grid = list(
            configurations(["dense", "cnn", "pca"], [32, 64], [1, 2], ["adam", "nag"])
        )
        self.assertEqual(len(grid), 14)
        self.assertEqual(len(set(grid)), 14)

    def test_invalid_configs(self):
        for opts in (
            dict(dim=0),
            dict(noise=1.01),
            dict(lr=float("nan")),
            dict(filters=(1, 0)),
            dict(model="other"),
        ):
            with self.assertRaises(ValueError):
                Config(**opts)
