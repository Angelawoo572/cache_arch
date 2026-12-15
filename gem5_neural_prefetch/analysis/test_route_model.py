"""Numerical and causal boundaries for the plan-conditioned indicator."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from route_eval import evaluation
from route_model import (
    FIELDS,
    GROUP,
    RECORD,
    Spec,
    ap,
    backward,
    calibrate,
    features,
    labels,
    metrics,
    pack,
    score,
    train,
)
from route_train import SEEDS, decide


class TestRouter(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.rng = rng
        self.r = np.zeros(512, dtype=RECORD)
        self.r["x"] = rng.integers(-127, 128, (len(self.r), 24))
        self.r["risk"] = self.r["x"][:, 0] > 0
        self.r["utility"] = (self.r["x"][:, 1] > 100).astype("f") - (self.r["x"][:, 2] > 110)
        self.spec = Spec("full", 4, 0.006)

    def test_input_layout(self):
        self.assertEqual(len(FIELDS), 24)
        self.assertEqual(RECORD.itemsize, 32)
        self.assertCountEqual([k for v in GROUP.values() for k in v], FIELDS)
        x = features(self.spec, self.r)
        self.r["risk"] = 1 - self.r["risk"]
        self.r["utility"] *= -1
        assert_array_equal(x, features(self.spec, self.r))
        self.assertEqual(self.spec.cost()["macs"], 104)
        self.assertEqual(self.spec.cost()["latency"], 6)

    def test_grad(self):
        x = self.rng.uniform(0, 0.5, (12, 24))
        p = [
            self.rng.uniform(0, 0.05, (24, 4)),
            np.full(4, 0.2),
            self.rng.normal(0, 0.2, (4, 2)),
            np.zeros(2),
        ]
        y = labels(self.r, "signed")[0][: len(x)].astype("d")

        def loss():
            w, b, v, c = p
            z = (x @ w + b) @ v + c
            return np.mean(
                np.logaddexp(0, z[:, 0]) - y[:, 0] * z[:, 0] + 0.5 * (z[:, 1] - y[:, 1]) ** 2
            )

        eps = 1e-6
        for w, dw in zip(p, backward(x, y, p), strict=True):
            for i in np.ndindex(w.shape):
                a = w[i]
                w[i] = a + eps
                high = loss()
                w[i] = a - eps
                low = loss()
                w[i] = a
                assert_allclose(dw[i], (high - low) / (2 * eps), atol=2e-9)

    def test_mask(self):
        spec = replace(self.spec, omit_group="pending")
        _, model, _ = next(train(spec, self.r, 17, [1]))
        expected = score(model, self.r["x"])
        self.r["x"][:, spec.mask()] = 127
        assert_array_equal(expected, score(model, self.r["x"]))

    def test_signed_scale(self):
        signed, q = labels(self.r, "signed")
        gain, p = labels(self.r, "gain")
        assert_allclose(signed[:, 1] * q, self.r["utility"])
        assert_allclose(gain[:, 1] * p, np.maximum(self.r["utility"], 0))

    def test_exhaustive_cutoffs_with_ties(self):
        pred = self.rng.integers(-2, 3, (len(self.r), 2), dtype="i2")
        cuts = calibrate(self.r["utility"], pred)
        actual = metrics(self.r, pred, cuts)
        best = max(
            metrics(self.r, pred, (i, j))["objective"] for i in range(-2, 4) for j in range(-2, 4)
        )
        self.assertAlmostEqual(best, actual["objective"])
        self.assertAlmostEqual(ap(self.r["risk"], pred[:, 0] * 0), self.r["risk"].mean())
        self.assertEqual(calibrate(np.zeros(len(pred)), pred), (-512, 512))

    def test_one_se_latency(self):
        rows = []
        for spec, mean in [(self.spec, 0.5), (replace(self.spec, layout="small"), 0.49)]:
            for i, seed in enumerate(SEEDS):
                rows.append(
                    dict(
                        seed=seed,
                        layout=spec.layout,
                        hidden=spec.hidden,
                        rate=spec.rate,
                        epoch=3,
                        objective=mean + i * 0.03,
                        risk_ap=0,
                        utility_ap=0,
                        permits=0,
                        retained=0,
                        **spec.cost(),
                    )
                )
        _, best, peak = decide(rows)
        self.assertEqual(peak["layout"], "full")
        self.assertEqual(best["layout"], "small")
        for row in rows:
            if row["layout"] == "small":
                row["objective"] -= 0.1
        self.assertEqual(decide(rows)[1]["layout"], "full")

    def test_no_cross_model_ranking(self):
        pred = self.rng.integers(-4, 5, (len(self.r), 2), dtype="i2")
        take = pred[:, 1] > 0
        z = evaluation("omit", 1, self.r, pred, take, "all")
        self.assertEqual(z["utility_ap"], "")
        self.assertEqual(z["risk_ap"], "")
        self.assertEqual(z["permitted"], take.sum())
        self.assertEqual(z["credit"], self.r["utility"][take].sum())

    def test_ties_to_even(self):
        p = [
            np.zeros((24, 4)),
            np.array([0.5, 1.5, 2.5, 3.5]) / 32,
            np.array([[0, 0], [1, -1], [1, -1], [1, -1]], "f"),
            np.zeros(2),
        ]
        pred = score(pack(self.spec, p), self.r["x"])
        self.assertTrue((pred[:, 0] == 8).all())
        self.assertTrue((pred[:, 1] == -8).all())


if __name__ == "__main__":
    unittest.main()
