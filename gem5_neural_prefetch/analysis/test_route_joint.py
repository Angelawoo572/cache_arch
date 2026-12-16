"""Synthetic tests for B history in the local Indicator."""

import unittest

import numpy as np
import route_fit
import route_joint as joint


def example(n):
    rng = np.random.default_rng(23)
    x = rng.integers(-32, 33, (n, 12), dtype="i1")
    hist = rng.integers(-32, 33, (n, 4, 8), dtype="i1")
    valid = rng.uniform(size=(n, 4)) > 0.3
    ids = rng.integers(0, 7, n, dtype="u4")
    ids[::3] = 0
    return x, hist, valid, ids


class LocalJoint(unittest.TestCase):
    def test_local_reproduces_route_fit(self):
        x, hist, valid, ids = example(1027)
        rows = np.zeros(len(x), [("x", "i1", 12), ("target", "u4")])
        rows["x"], rows["target"] = x, ids
        ref = route_fit.train(rows, 81, list(range(12)), "target", 8, 0.01, [1, 3])
        models = joint.train(x, hist, valid, ids, 81, "local", 0.01, [1, 3])
        for (epoch, m), (ep, weights) in zip(models, ref, strict=True):
            self.assertEqual(epoch, ep)
            z = joint.predict(m, x, hist, valid)
            self.assertEqual(z.dtype, np.int32)
            np.testing.assert_array_equal(z, route_fit.score(rows, list(range(12)), weights))

    def test_empty_history_never_reads_stale_features(self):
        x, hist, valid, ids = example(25)
        valid.fill(False)
        for kind in joint.HEADS:
            _, m = next(joint.train(x, hist, valid, ids, 37, kind, 0.01, [2]))
            z = joint.predict(m, x, hist, valid)
            np.testing.assert_array_equal(z, joint.predict(m, x, np.zeros_like(hist), valid))
            c = joint.cost(m)
            self.assertEqual(c["bytes"], c["model_bytes"] + c["history_bytes"] + c["working_bytes"])
            self.assertEqual(c["pending_bytes"], 0 if kind == "local" else 198)
            self.assertEqual(c["history_bytes"], 0 if kind == "local" else 1808)
            self.assertEqual(
                c["macs"], {"local": 104, "latest": 168, "mean": 168, "one": 296, "two": 488}[kind]
            )

    def test_masked_reads_follow_local_query(self):
        hist = np.zeros((2, 4, 8), "i4")
        hist[:, :, 0] = [60, 11, -20, 33]
        hist[:, :, 1] = [127, 127, -127, 127]
        valid = np.array([[False, True, True, False]] * 2)
        x = np.zeros((2, 12), "i4")
        x[:, 0] = [-127, 127]
        q, k = np.zeros((12, 2), "i4"), np.zeros((8, 2), "i4")
        q[0, 0] = k[1, 0] = 2
        m = joint.Model("two", (), ((q, k, 1, 1, 5), (-q, k, 1, 1, 5)))
        z = joint._context(m, x, hist, valid)
        np.testing.assert_array_equal(z[:, [0, 8]], [[-20, 11], [11, -20]])
        np.testing.assert_array_equal(z, joint._context(m, x, hist[:, ::-1], valid[:, ::-1]))
        for kind, want in [("latest", -20), ("mean", -5)]:
            m = joint.Model(kind, (), ())
            self.assertTrue((joint._context(m, x, hist, valid)[:, 0] == want).all())

    def test_two_head_credit_gradient(self):
        x, hist, valid, ids = example(8)
        x, hist = x.astype("f8") / 32, hist.astype("f8") / 32
        valid[0] = False
        valid[1:3] = True
        y, weights = joint._weights(ids)
        params = tuple(p.astype("f8") for p in joint._initial("two", 123)[0])

        def loss():
            z, _ = joint._grad(x, hist, valid, y, weights, params)
            return (weights * (np.logaddexp(0, z) - y * z)).mean()

        _, grads = joint._grad(x, hist, valid, y, weights, params)
        for p, g in zip(params, grads, strict=True):
            delta = 1e-6
            numeric = np.empty_like(p)
            for i in np.ndindex(p.shape):
                orig = p[i]
                p[i] = orig + delta
                hi = loss()
                p[i] = orig - delta
                lo = loss()
                p[i] = orig
                numeric[i] = (hi - lo) / (2 * delta)
            np.testing.assert_allclose(numeric, g, atol=1e-8)
        for g in grads[-2:]:
            self.assertTrue(np.linalg.norm(g[:, :2]) > 0)
            self.assertTrue(np.linalg.norm(g[:, 2:]) > 0)
