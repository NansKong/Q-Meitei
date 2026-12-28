import unittest
import numpy as np
from candidates import state
from rank import km, score
from demo import toy


class TestDemo(unittest.TestCase):
    def test_state(self):
        x = np.random.default_rng(1).normal(size=(20, 6))
        a = state(x)
        np.testing.assert_allclose(np.sum(a * a, axis=1), 1)
        k = km(x, 20, "quantum", 0.15)
        np.testing.assert_allclose(np.diag(k), 1)
        self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-9)
        p = state(x, False)
        np.testing.assert_allclose(
            (p @ p.T) ** 2,
            np.prod(np.cos(x[:, None] - x[None, :]) ** 2, axis=2),
            atol=1e-10,
        )

    def test_ranking(self):
        s = np.zeros((3, 12))
        s[0, 0] = 1
        s[1, :2] = 1
        m = np.zeros_like(s, dtype=bool)
        m[:2, 0] = True
        np.testing.assert_equal(score(s.ravel(), m).ravel(), [1, 1.5, np.inf])

    def test_train_candidates(self):
        _, (f, t) = toy(0, 160)
        self.assertTrue(np.isfinite(f).all())
        self.assertTrue((t == np.arange(160)[:, None]).any(1).all())


if __name__ == "__main__":
    unittest.main()
