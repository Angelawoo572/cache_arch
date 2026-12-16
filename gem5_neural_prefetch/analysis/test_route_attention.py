"""Controlled temporal examples and finite-difference checks for A."""

import unittest

import numpy as np
import route_attention as model
from route_attention import Shape, cost, score


def empty(shape):
    return {"shape": shape, "cnn": np.zeros(8, "i4"), "gain": np.ones(shape.heads, "i4")}


class TemporalReader(unittest.TestCase):
    def test_readout_uses_context_and_zero_padding(self):
        x = np.zeros((1, 1, 11), "i1")
        x[0, 0, [0, 7, 9]] = [2, 5, -1]
        image = empty(Shape("cnn", 0, 0))
        image["cnn"][:] = [1, 2, 3, 4, 5, 6, 7, 8]
        z = score(x, image)
        self.assertEqual(z.dtype, np.int32)
        np.testing.assert_array_equal(z[0] + 7, [6, 4, 2, 0, 0, 25, 20, 15])

    def test_zero_history_has_no_vote(self):
        x = np.zeros((3, 3, 11), "i1")
        x[0, 1, :2] = [25, -25]
        x[1, 1] = x[0, 1]
        # A row with only context is valid. Both signs round away from zero.
        x[1, 2, 10] = 1
        for kind in ("mean", "relative"):
            image = empty(Shape(kind, 1, 2))
            image["bias"] = np.zeros((1, 2), "i4")
            z = score(x, image)
            np.testing.assert_array_equal(z[:, :2], [[25, -25], [13, -13], [0, 0]])

    def test_query_changes_retrieval_without_moving_values(self):
        x = np.zeros((2, 3, 11), "i1")
        x[:, 0, 9] = [127, -127]
        x[:, 1, 9] = 127
        x[:, 1, 1] = 90
        x[:, 2, 9] = -127
        x[:, 2, 2] = 50
        image = empty(Shape("attention", 1, 2))
        projection = np.zeros((11, 2), "i4")
        projection[9, 0] = 2
        image.update(q=[projection], k=[projection], shift=[(1, 1, 5)], bias=np.zeros((1, 2), "i4"))
        z = score(x, image)
        np.testing.assert_array_equal(z[:, 1:3], [[90, 0], [0, 50]])
        np.testing.assert_array_equal(z, score(x[:, [0, 2, 1]], image))
        image["shape"] = Shape("relative", 1, 2)
        image["bias"][:] = [-127, 127]
        np.testing.assert_array_equal(score(x, image)[:, 1:3], [[0, 50], [0, 50]])

    def test_gradient_with_padding_and_two_heads(self):
        rng = np.random.default_rng(37)
        x = rng.normal(size=(4, 3, 11))
        x[0, 1:] = x[1, 1] = 0
        valid = x[:, 1:].any(2)
        tiles = model.patches(x[:, 0], 8, 5)
        y = rng.uniform(size=(4, 8))
        price = y.mean()
        shape = Shape("attention", 2, 2)
        w = model._initial(shape, 42)[0].astype("f8")
        w[9:11] = [0.4, -0.2]

        def loss(weights):
            z, _ = model._loss_grad(x, tiles, valid, y, price, shape, weights)
            return (price * np.logaddexp(0, z) + y * np.logaddexp(0, -z)).sum() / len(x)

        _, grad = model._loss_grad(x, tiles, valid, y, price, shape, w)
        step = 1e-5
        numerical = [(loss(w + dw) - loss(w - dw)) / (2 * step) for dw in np.eye(len(w)) * step]
        np.testing.assert_allclose(grad, numerical, atol=1e-8)

    def test_control_cost_and_reproducibility(self):
        cnn = cost(Shape("cnn", 0, 0))
        self.assertEqual((cnn["macs"], cnn["ii"], cnn["latency"]), (43, 3, 9))
        shape = Shape("attention", 2, 4)
        c = cost(shape)
        self.assertEqual(c["macs"], 43 + 2 * (22 * 5 + 2 * 4 + 8 * 4 + 8))
        self.assertEqual(c["history_bytes"], 32 * 11 * 4)
        self.assertEqual(c["lut_bytes"], 128)
        rng = np.random.default_rng(5)
        x = rng.integers(-127, 128, (32, 5, 11), dtype="i1")
        y = rng.uniform(size=(len(x), 8)).astype("f")

        def fit():
            epochs = model.train(x, y, shape, 17, 0.01, [1, 2])
            return [score(x, image) for _, image in epochs]

        np.testing.assert_array_equal(fit(), fit())
