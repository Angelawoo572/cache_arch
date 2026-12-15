"""Checks for the projection on the four fixed hidden activations."""

import unittest

import numpy as np
from neural_model import SIGMOID_LUT
from sklearn.metrics import average_precision_score
from third_output import fit, quantize, score, stats


class ConfidenceTests(unittest.TestCase):
    def test_byte_ranking_ties(self):
        s = np.array([12, 12, 14, 0, 51, 111, 111], dtype="u1")
        y = np.array([1, 0, 1, 1, 0, 0, 1], dtype="u1")
        m = stats(s, y, 12)
        self.assertEqual(m["sent"], 6)
        self.assertEqual(m["tp"], 3)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["ap"], average_precision_score(y, s))

    def test_no_hidden_update_and_four_coefficients(self):
        rng = np.random.default_rng(355)
        h = rng.integers(0, 129, (2000, 4), dtype="u1")
        before = h.copy()
        y = np.array(h[:, 0] > h[:, 1], dtype="u1")
        _, p = next(fit(h, y, 123, 0.02, [1]))
        np.testing.assert_array_equal(h, before)
        self.assertEqual(5, len(p))
        for bits in [4, 8]:
            q = quantize(p, bits)
            self.assertTrue(max(map(abs, q["weights"])) < 2 ** (bits - 1))
            self.assertEqual(score(h, q).shape, (len(h),))
            self.assertEqual(score(h, q).dtype, np.uint8)

    def test_saturation_and_ties(self):
        h = np.array([[128, 0, 0, 0], [0, 128, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]], "u1")
        q = {"weights": [3, -3, 0, 0], "bias": 0, "shift": -1}
        np.testing.assert_array_equal(score(h, q), SIGMOID_LUT[[256, 0, 130, 132]])
