"""Gradient, integer arithmetic and learning checks for position ranking."""

import unittest

import numpy as np
import route_field_model as model


class FieldRanker(unittest.TestCase):
    def test_shared_credit_gradient(self):
        rng = np.random.default_rng(205)
        x = rng.normal(size=(3, 15))
        keys = rng.normal(size=(3, 4, 8))
        reward = np.array([[0.1, 0.5, 0, 0], [0, 0, 0, 0], [0, 0, 0.25, 0.25]])
        for kind in model.HEADS:
            params = tuple(a.astype("f8") for a in model._initial(13, kind))

            def loss():
                return model._loss_grad(kind, x, keys, reward, params)[0]

            _, grads = model._loss_grad(kind, x, keys, reward, params)
            for p, g in zip(params, grads, strict=True):
                epsilon = 1e-5
                numeric = np.empty_like(g)
                for i in np.ndindex(p.shape):
                    saved = p[i]
                    p[i] = saved + epsilon
                    hi = loss()
                    p[i] = saved - epsilon
                    lo = loss()
                    p[i] = saved
                    numeric[i] = (hi - lo) / (2 * epsilon)
                np.testing.assert_allclose(numeric, g, atol=1e-7)

    def test_position_is_learned_and_serialized(self):
        n = 64
        x = np.zeros((n, 15), "i1")
        keys = np.zeros((n, 4, 8), "i1")
        x[:, 0] = 32
        winners = np.arange(n) % 4
        keys[:, :, 0] = -32
        keys[np.arange(n), winners, 0] = 32
        reward = (keys[:, :, 0] > 0).astype("f")
        reward[::5] = 0
        positive = reward.any(1)
        for kind in model.HEADS:

            def fit(mask):
                ((_, result),) = model.train(
                    x[mask], keys[mask], reward[mask], 37, kind, 0.03, [80]
                )
                return result

            m = fit(slice(None))
            text = model.serialize(m)
            self.assertEqual(model.serialize(fit(positive)), text)
            image = model.parse(text)
            self.assertEqual(model.serialize(image), text)
            z = model.predict(image, x, keys)
            self.assertEqual(z.dtype, np.int32)
            np.testing.assert_array_equal(z.argmax(1), winners)
            np.testing.assert_array_equal(model.predict(m, x, keys[:, ::-1]), z[:, ::-1])

    def test_normalized_head_mixture(self):
        # Each head prefers a different candidate. Head 0 has two equally
        # favored keys, so head 1 should break the tie in favor of slot 2.
        q, k = np.zeros((15, 2), "i4"), np.zeros((8, 2), "i4")
        q[0, 0] = k[0, 0] = 2
        a = (1, 1, 5, q, k)
        b = (1, 1, 5, q, -k)
        x = np.zeros((2, 15), "i1")
        x[:, 0] = [127, -127]
        keys = np.zeros((2, 3, 8), "i1")
        keys[:, :, 0] = [127, 127, -127]
        one = model.predict(model.Model("one", (a,)), x, keys)
        np.testing.assert_array_equal(one.argmax(1), [0, 2])
        two = model.predict(model.Model("two", (a, b)), x, keys)
        np.testing.assert_array_equal(two.argmax(1), [2, 2])
        np.testing.assert_array_equal(two[:, 0] * 2, two[:, 2])

    def test_cost_counts_cached_query_once(self):
        for kind, macs, cycles in (("mlp", 348, 15), ("one", 174, 10), ("two", 380, 43)):
            c = model.cost(model.Model(kind, ()))
            self.assertEqual(c["macs"], macs)
            self.assertEqual(c["latency"], cycles)
            self.assertEqual(c["bytes"], c["model_bytes"] + c["working_bytes"])
            self.assertEqual(c["lut_reads"], 16 if kind == "two" else 0)
