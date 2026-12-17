"""Directed checks for the independently normalized producer heads."""

import unittest

import numpy as np
import producer_heads as model


class ProducerHeads(unittest.TestCase):
    def test_cross_entropy_gradient_over_probabilities(self):
        rng = np.random.default_rng(9)
        q = rng.normal(0, 0.5, (3, 8))
        keys = rng.normal(0, 0.5, (3, 2, 8))
        valid = np.array([[True, True], [True, False], [True, True]])
        y = np.array([[0.25, 0.75, 0], [0, 0, 1], [0, 1, 0]])
        for heads in model.HEADS:
            p = tuple(w.astype("f8") for w in model.initial(11, heads, 2))
            loss, grad = model.loss_grad(p, q, keys, y, valid)
            # Evaluate each head independently, then average its probabilities.
            a, b, null = p
            mean_prob = np.zeros_like(y)
            for i, z in enumerate(null):
                sl = slice(2 * i, 2 * i + 2)
                proj = q @ a[:, sl]
                scores = np.einsum("ij,ikj->ik", proj, keys @ b[:, sl])
                scores[~valid] = -np.inf
                prob = np.exp(np.column_stack((scores, proj @ z)))
                mean_prob += prob / prob.sum(1, keepdims=True) / heads
            self.assertAlmostEqual(loss, -(y[y > 0] * np.log(mean_prob[y > 0])).sum() / len(q))
            for w, derivative in zip(p, grad, strict=True):
                numeric = np.empty_like(w)
                step = 1e-5
                for index in np.ndindex(w.shape):
                    saved = w[index]
                    w[index] = saved + step
                    hi = model.loss_grad(p, q, keys, y, valid)[0]
                    w[index] = saved - step
                    lo = model.loss_grad(p, q, keys, y, valid)[0]
                    w[index] = saved
                    numeric[index] = (hi - lo) / (2 * step)
                np.testing.assert_allclose(derivative, numeric, atol=1e-7)

    def test_head_normalization_and_lag_limit(self):
        f = np.zeros(3, model.FRAME)
        f["q"][:, 0] = 32
        f["lag"][0, :2] = [1, 2]
        f["lag"][1, :2] = [1, model.HISTORY + 1]
        f["lag"][2, 0] = model.HISTORY + 1
        f["key"][:, 0, 0] = f["key"][:, 1, 1] = 32
        wq, wk = np.zeros((2, 8, 2), "i4")
        wq[0] = 32
        # Head 0 ties the real keys. Head 1 favors key 1. Null scores zero.
        wk[0, 0] = wk[1, 0] = wk[1, 1] = 32
        count = model.counts(f)
        self.assertEqual(count.tolist(), [2, 1, 0])
        idx, margin = model.integer(f, (wq, wk, np.zeros((2, 1), "i4")), count)
        self.assertEqual(idx.tolist(), [1, 0, 0])

        def expected(weights):
            return (weights * 1024 + weights.sum() // 2) // weights.sum()

        z = model.LUT[16]
        first = expected(np.array([255, 255, z]))
        second = expected(np.array([z, 255, z]))
        single = expected(np.array([255, z]))
        self.assertEqual(margin[0], first[1] - first[2] + second[1] - second[2])
        self.assertEqual(margin[1], single[0] - single[1])
        self.assertEqual(margin[2], 0)

    def test_maximum_f1_does_not_split_ties_or_include_missing_keys(self):
        f = np.zeros(4, model.FRAME)
        f["gaps"][:, 0] = [1, 0, 0, 1]
        count = np.array([1, 1, 1, 0])
        best = np.zeros(len(f), "i4")
        margin = np.array([-1, -1, -2, 0])
        cut = model.threshold(f, count, best, margin)
        result = model.measure(f, count, best, margin, cut, 2, 2)
        self.assertEqual(cut, -1)
        self.assertEqual((result["positive"], result["sent"], result["hits"]), (2, 2, 1))
        self.assertEqual(result["f1"], 0.5)

    def test_budget_and_serialization_match_cpp(self):
        self.assertEqual(model.timing(1, 4, 8), (324, 11, 12))
        self.assertEqual(model.timing(2, 2, 1), (72, 36, 37))
        self.assertEqual(model.timing(2, 2, 8), (324, 64, 65))
        self.assertEqual(model.timing(4, 4, 8), (1296, 148, 149))
        self.assertEqual(model.timing(4, 4, 0), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
