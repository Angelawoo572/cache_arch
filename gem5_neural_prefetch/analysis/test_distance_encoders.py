"""Directed checks on the frozen-state distance model diagnostic."""

import unittest

import numpy as np
from address_temporal import pack
from distance_encoders import (
    FAMILIES,
    Model,
    decode,
    encode,
    evaluate,
    forward,
    gradients,
    resources,
    train,
)
from distance_encoders_probe import retention
from sklearn.metrics import average_precision_score


class DistanceEncoders(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1431)
        self.x = self.rng.uniform(size=(11, 11))
        self.h = self.rng.uniform(size=(11, 8, 11))
        self.y = self.rng.uniform(size=(11, 9))
        self.y[:5, -1] = 0
        self.y[5:, :-1] = 0
        self.y[5:, -1] = 1

    def test_gradients(self):
        for kind in FAMILIES:
            with self.subTest(kind=kind):
                shape = Model(kind, 4, 2 if kind in ("cnn", "tcn") else 0)
                p = [v.astype("d") for v in shape.init(11, 8, self.y, self.rng)]
                # Avoid kinks when the previous temporal block is entirely zero.
                for bias in p[1::2]:
                    bias += 0.125
                z, cache = forward(shape, p, self.x, self.h)
                grad = gradients(shape, p, cache, z, self.y)

                def loss(s=shape, params=p):
                    a, _ = forward(s, params, self.x, self.h)
                    e = np.exp(a - a.max(1, keepdims=True))
                    return -np.sum(self.y * np.log(e / e.sum(1, keepdims=True))) / len(a)

                eps = 1e-7
                for k, m in enumerate(p):
                    r = self.rng.normal(size=m.shape)
                    m += eps * r
                    more = loss()
                    m -= 2 * eps * r
                    less = loss()
                    m += eps * r
                    self.assertAlmostEqual(np.sum(grad[k] * r), (more - less) / (2 * eps), places=5)

    def test_mac_counts_and_parity(self):
        for kind in FAMILIES:
            shape = Model(kind, 4, 2 if kind in ("cnn", "tcn") else 0)
            p = shape.init(11, 8, self.y, self.rng)
            m = resources(shape, 11, 8)
            self.assertEqual(sum(a.size for a in p), m["parameters"])
            self.assertGreaterEqual(m["macs"], sum(a.size for a in p[::2]))
            img = pack(p)
            a, _ = forward(shape, img, self.x, self.h, True)
            b, _ = forward(shape, decode(encode(img)), self.x, self.h, True, True)
            np.testing.assert_array_equal(a, b)
            _, img = next(train(shape, self.x, self.h, self.y, 7, 0.01, [1]))
            self.assertEqual(len(img) * 2, len(p))

    def test_cut(self):
        z = np.array([[1, 3, 4], [5, 2, -4], [0, 1, 2], [3, 1, 1]], dtype="i2")
        y = np.array([[0, 0, 1], [0.4, 0, 0], [0, 0, 1], [0, 0.3, 0]], dtype="f")
        p = evaluate(z, y)
        self.assertAlmostEqual(
            p["ap"], average_precision_score(y[:, -1] == 0, z[:, :-1].max(1) - z[:, -1])
        )
        self.assertEqual(p["sent"], 1)
        self.assertAlmostEqual(p["precision"], 1)
        self.assertAlmostEqual(p["recall"], 0.5)
        self.assertAlmostEqual(p["score"], 0.4 / 0.7 - 0.25)
        self.assertEqual(evaluate(z, y, 257)["score"], 0)

    def test_retention_calibration(self):
        # Retention has a smaller denominator than the oracle when top-1 misses.
        z = np.array([[1, 2, 0], [1, 2, 0], [5, 2, 6], [0, 7, 8]], dtype="i2")
        y = np.array([[0, 0.25, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype="f")
        self.assertEqual(evaluate(z, y)["cut"], 257)
        self.assertEqual(retention(z, y), 2)
        self.assertEqual(retention(z[1:], y[1:]), 257)
