"""Numerical and ranking checks for the address encoder comparison."""

import unittest

import address_temporal as a
import numpy as np
from address_temporal_order import shuffle
from address_temporal_timing import delay


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(783)
        self.x = self.rng.normal(size=(7, 3))
        self.seq = self.rng.normal(size=(7, 8, 3))
        self.seq[:, :, 0] = 1
        self.seq[0] = 0
        self.seq[1, :6] = 0
        self.y = self.rng.uniform(size=(7, 5))

    @staticmethod
    def shapes():
        return [
            a.Shape(k, 0 if k == "mlp" else 4, 2)
            for k in ("mlp", "flat", "tcn", "gru", "attention")
        ]

    def test_gradients(self):
        for shape in self.shapes():
            with self.subTest(arch=shape.arch):
                p = [v.astype("d") for v in shape.init(self.x, self.seq, self.y, self.rng)]
                # Keep ReLUs off the nondifferentiable origin on cold histories.
                for b in p[1::2]:
                    b += 0.125
                z, cache = a.predict(shape, p, self.x, self.seq)
                grads = a.gradient(shape, p, cache, self.y, z)

                def loss(shape=shape, p=p):
                    logits, _ = a.predict(shape, p, self.x, self.seq)
                    return -(self.y * np.log(a.softmax(logits))).sum() / len(logits)

                eps = 1e-6
                for mat, g in zip(p, grads, strict=True):
                    direction = self.rng.normal(size=g.shape)
                    mat += eps * direction
                    plus = loss()
                    mat -= 2 * eps * direction
                    minus = loss()
                    mat += eps * direction
                    self.assertAlmostEqual(
                        (plus - minus) / (2 * eps), float((direction * g).sum()), places=6
                    )

    def test_integer_and_history_bounds(self):
        for shape in self.shapes():
            p = shape.init(self.x, self.seq, self.y, self.rng)
            w = a.pack(p)
            y = a.integer(shape, w, self.x, self.seq)
            other = self.seq.copy()
            other[:, :4, :] = 1
            np.testing.assert_array_equal(y, a.integer(shape, w, self.x, other, exact=True))
            np.testing.assert_array_equal(y, a.integer(shape, w, self.x, self.seq, exact=True))
            if shape.arch == "attention":
                np.testing.assert_array_equal(
                    y, a.integer(shape, w, self.x, other[:, [0, 1, 2, 3, 7, 6, 5, 4]])
                )

    def test_shuffle_retains_mask_and_whole_observations(self):
        shuffled = shuffle(self.seq, 4, 123, 2)
        self.assertFalse(np.array_equal(shuffled, self.seq))
        np.testing.assert_array_equal(shuffled[:, :4], self.seq[:, :4])
        np.testing.assert_array_equal(shuffled[:, :, 0], self.seq[:, :, 0])
        for before, after in zip(self.seq, shuffled, strict=True):
            self.assertEqual(sorted(map(tuple, before)), sorted(map(tuple, after)))

    def test_mac_delay(self):
        self.assertEqual(delay(0, "serial", 6), 13)
        self.assertEqual(delay(4, "parallel", 6), 13)
        self.assertEqual(delay(43, "parallel", 6), 50)
        self.assertEqual(delay(43, "serial", 6), 56)

    def test_select_by_mean_credit(self):
        rows = []
        for epoch, values in [(1, [0.1, 0.8]), (2, [0.5, 0.5])]:
            for seed, credit in enumerate(values):
                rows.append(
                    {
                        "arch": "gru",
                        "history": 4,
                        "width": 2,
                        "lr": 0.01,
                        "epoch": epoch,
                        "seed": seed,
                        "query_macs": 64,
                        "model_bytes": 240,
                        "credit1": credit,
                        "mrr": 0.2,
                        "top1": 0.3,
                        "top4": 0.7,
                        "credit4": 0.81,
                        "tied": 0,
                    }
                )
        self.assertEqual([r["epoch"] for r in a.select(rows) if r["selected"]], [2])

    def test_credit_and_rank_ties(self):
        scores = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
        y = np.array([[0, 1, 0, 0, 0], [0, 2, 3, 0, 0]])
        result = a.metrics(scores, y)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["top4"], 1)
        self.assertEqual(result["credit1"], 0.5)
        self.assertEqual(result["credit4"], 1)
        self.assertEqual(result["mrr"], 0.75)
        self.assertEqual(result["tied"], 0.5)
