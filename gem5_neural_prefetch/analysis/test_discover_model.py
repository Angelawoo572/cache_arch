"""Small reproducible checks of retrieval, distance supervision and calibration."""

import unittest

import advance_train as step
import discover_train as attention
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def derivatives(p, grad, loss, eps, tol):
    for a, g in zip(p, grad, strict=True):
        for i in np.ndindex(a.shape):
            z = a[i]
            a[i] = z + eps
            hi = loss()
            a[i] = z - eps
            lo = loss()
            a[i] = z
            assert_allclose(g[i], (hi - lo) / (2 * eps), atol=tol)


class Discovery(unittest.TestCase):
    def test_shared_slots_and_null(self):
        a = np.zeros(4, attention.FRAME)
        a["count"] = [2, 4, 5, 6]
        a["exact"] = [0, 5, 1, 32]
        _, _, y, ok = attention.unpack(a, 4)
        assert_array_equal(
            y, [[0, 0, 0, 0, 1], [0.5, 0, 0.5, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]]
        )
        assert_array_equal(ok[0], [True, True, False, False])

    def test_attention_derivatives(self):
        rng = np.random.default_rng(811)
        q = rng.uniform(-1, 1, (5, 8)).astype("f")
        k = rng.uniform(-1, 1, (5, 3, 8)).astype("f")
        y = np.eye(4, dtype="f")[[0, 1, 2, 3, 1]]
        ok = np.ones((5, 3), bool)
        ok[0, 2] = False
        p = attention.parameters(811, 3, 2)

        def loss():
            z = q @ p[0]
            logits = np.einsum("ijk,ik->ij", k @ p[1] + p[2][:-1], z)
            logits[~ok] = -1e8
            a = np.column_stack((logits, z @ p[2][-1])).astype("d")
            return np.mean(np.log(np.exp(a).sum(1)) - (a * y).sum(1))

        derivatives(p, attention.grad(p, q, k, y, ok, True), loss, 1e-3, 5e-5)

    def test_position_ablation(self):
        q = np.ones((4, 8), "f")
        k = np.ones((4, 2, 8), "f")
        y = np.eye(3, dtype="f")[[0, 1, 0, 2]]
        p = attention.parameters(811, 2, 2)
        g = attention.grad(p, q, k, y, np.ones((4, 2), bool), False)
        assert_array_equal(g[-1][:-1], 0)

    def test_distance_shared_ownership(self):
        ids = np.zeros((4, 9), "u4")
        ids[0, :2] = [1, 2]
        ids[1, 5] = 1
        ids[2, 0] = 1
        y = step.credit(ids, ids > 0)
        self.assertAlmostEqual(y[0, 0], 1 / 3)
        self.assertEqual(y[0, 1], 1)
        self.assertEqual(y[3, -1], 1)
        self.assertEqual(y[1, -1], 0)
        self.assertAlmostEqual(y.sum(), 3, places=6)
        self.assertNotIn(21, step.features("all"))

    def test_distance_derivatives(self):
        rng = np.random.default_rng(811)
        x = rng.uniform(-1, 1, (10, 5))
        p = [
            rng.uniform(-0.1, 0.1, (5, 3)),
            np.full(3, 0.5),
            rng.normal(0, 0.2, (3, 10)),
            np.zeros(10),
        ]
        y = np.eye(10)
        y[1, 1] = 0.25
        y[1, 4] = 0.5

        def loss():
            a = (x @ p[0] + p[1]) @ p[2] + p[3]
            return np.mean(np.log(np.exp(a).sum(1)) * y.sum(1) - (a * y).sum(1))

        derivatives(p, step.gradient(p, x, y), loss, 1e-6, 1e-9)

    def test_integer_margin_calibration(self):
        rng = np.random.default_rng(811)
        x = rng.integers(-127, 128, (50, 5), dtype=np.int8)
        p = step.quantize(step.initial(15, 5, 4))
        z = step.scores(p, x)
        y = np.eye(10)[z.argmax(1)]
        cuts = np.unique(z[:, :-1].max(1) - z[:, -1])
        best = step.evaluate(p, (x, y))
        self.assertEqual(best["f1"], max(step.evaluate(p, (x, y), int(k))["f1"] for k in cuts))
        self.assertIn(best["cut"], cuts)


if __name__ == "__main__":
    unittest.main()
