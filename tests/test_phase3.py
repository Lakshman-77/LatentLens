import unittest
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from latentlens import Config, Pipeline
from latentlens.cnn import Phase2CNN, CNN
from latentlens.bench import check, TorchCNN
from latentlens.robustness import corrupt, KINDS, sweep
from latentlens.analysis_report import write


class OptimizedTests(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(5).random((17, 784), dtype=np.float32)
        self.y = np.arange(17) % 5

    def test_phase2_equivalence(self):
        for x in (self.X, np.ones_like(self.X), np.zeros_like(self.X)):
            old, fast = [
                cls(np.random.default_rng(9), (4, 7), 18) for cls in (Phase2CNN, CNN)
            ]
            np.testing.assert_allclose(
                fast.predict_proba(x), old.predict_proba(x), atol=2e-6
            )
            a, ga = old.loss_and_gradients(x, self.y)
            b, gb = fast.loss_and_gradients(x, self.y)
            self.assertAlmostEqual(a, b, places=5)
            for key in ga:
                for v, w in zip(ga[key], gb[key]):
                    np.testing.assert_allclose(v, w, atol=2e-6)

    def test_split_batches(self):
        x = np.tile(self.X, (8, 1))
        m = CNN(np.random.default_rng(3))
        np.testing.assert_allclose(
            m.predict_proba(x), np.tile(m.predict_proba(self.X), (8, 1)), atol=1e-6
        )

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch comparison")
    def test_pytorch(self):
        old, fast = [cls(np.random.default_rng(5)) for cls in (Phase2CNN, CNN)]
        errors = check(fast, old, TorchCNN(fast), self.X, self.y)
        self.assertLess(errors["torch"]["gradient_error"], 1e-5)

    def test_corruptions(self):
        before = self.X.copy()
        for kind in KINDS:
            np.testing.assert_array_equal(corrupt(self.X, kind, 0, 7), before)
            np.testing.assert_array_equal(
                corrupt(self.X, kind, 0.3, 1), corrupt(self.X, kind, 0.3, 1)
            )
            with self.assertRaises(ValueError):
                corrupt(self.X, kind, 2, 2)
        np.testing.assert_array_equal(
            corrupt(self.X, "mask", 1, 42), np.zeros_like(before)
        )
        self.assertEqual(set(np.unique(corrupt(self.X, "salt-pepper", 1, 42))), {0, 1})
        np.testing.assert_array_equal(self.X, before)

    def test_sweep(self):
        model = Pipeline(Config())
        rows, trials = sweep(
            {"1-copy": model, "2-copy": model},
            self.X,
            self.y,
            ["mask"],
            [0, 0.5],
            [19, 27],
        )
        self.assertEqual(len(trials), 6)
        self.assertEqual(rows[2]["accuracy"], rows[3]["accuracy"])
        self.assertAlmostEqual(
            rows[2]["drop_pp"], 100 * (rows[0]["accuracy"] - rows[2]["accuracy"])
        )
        with TemporaryDirectory() as tmp:
            write(
                Path(tmp), dict(validation_count=17, noise_seeds=[19, 27], results=rows)
            )
            self.assertIn("Masked pixels", (Path(tmp) / "report.html").read_text())
