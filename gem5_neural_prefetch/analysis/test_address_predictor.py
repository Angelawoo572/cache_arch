"""Synthetic address, timing and artifact checks. No raw traces required."""

import json
import unittest

import numpy as np
from address_data import DELTA, EDGE, GAP, KEY, OUT, code, target_edges
from address_infer import score_tree
from address_model import Spec, cost, integer, pack, targets, vocabulary
from address_replay import Outcome, Window
from address_report import only, summary, table
from address_runtime import build, capacity, choose, score


class AddressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_split_identity_and_cross_tap(self):
        # P supplies the first half of demand 1. Demand 0 has a late half.
        e = np.zeros(4, dtype=EDGE)
        e["id"] = [0, 1, 3, 3]
        e["delta"] = [-1, 3, 4, 5]
        e["flags"] = [1, 2, 1, 1]
        gaps = np.zeros(2, dtype=GAP)
        gaps["need"] = 3
        gaps["observed"] = [0, 1]
        s = Outcome(e, gaps, np.arange(4), np.ones(4, bool), -1)
        r = s.evaluate(e["delta"], True)
        self.assertEqual(r["net"], 1)
        self.assertEqual(r["success"], 3)
        self.assertEqual(r["hit"], 1)
        self.assertEqual(s.evaluate(np.zeros(4))["net"], 0)

    def test_shared_credit_does_not_cross_split(self):
        e = np.zeros(4, dtype=EDGE)
        e["id"] = [0, 0, 0, 1]
        e["delta"] = [1, 2, 3, -2]
        e["flags"] = 1
        rows, idx, v = target_edges("credit", e, None, np.arange(4), np.array([0, 1, 1, 1], bool))
        np.testing.assert_array_equal(rows, [1, 2, 3])
        np.testing.assert_array_equal(DELTA[idx], [2, 3, -2])
        np.testing.assert_allclose(v, [0.5, 0.5, 1.0])
        np.testing.assert_array_equal(code(DELTA), np.arange(128))

    def test_fifo_and_invalid(self):
        line = np.array([90, 90, 90, 90, 63])
        q = np.array([[3, -2], [3, 1], [3, 1], [3, 1], [-1, 2]])
        actual = choose(line, q, [1, 0, 1, 1, 1], 2)
        np.testing.assert_array_equal(actual, [3, 0, 1, 0, 2])

    def test_concurrent_queries_and_deadline(self):
        np.testing.assert_array_equal(capacity([1, 2, 4, 6, 10], 4), [1, 0, 0, 1, 1])
        s = object.__new__(Window)
        s.clock = np.array([1, 5, 9, 13])
        s.used = np.array([1, 2, 3])
        s.at = s.clock[s.used]
        s.slot = s.at + np.array([13, 14, 19])
        s.cache = {}
        np.testing.assert_array_equal(s.ready(3, 6), [1, 1, 1])
        np.testing.assert_array_equal(s.ready(3, 7), [0, 1, 1])
        np.testing.assert_array_equal(s.ready(3, 6, "serial"), [0, 0, 1])
        np.testing.assert_array_equal(s.ready(6, 6), [0, 1, 0])

    def test_boundaries_and_vocabulary(self):
        y = np.eye(128, dtype="f")
        for kind in ["frequent", "bins", "factor", "dense", "bitmap"]:
            s = Spec(output=kind, width=8 if kind in ["frequent", "bins"] else 128)
            vocab = vocabulary(y, s)
            self.assertEqual(len(set(vocab)), s.width)
            v = targets(s, y, vocab)
            self.assertEqual(v.shape, (128, 24 if kind == "factor" else s.width))
        t = [[0, 3, 1, 2, 0], [-2, -2, -1, -1, 1], [-2, -2, -1, -1, 3]]
        np.testing.assert_array_equal(score_tree(np.array([[3, 0], [4, 0]]), t), [1, 3])

    def test_integer_path(self):
        rng = np.random.default_rng(715)
        for bits in (4, 8):
            for width in (4, 8, 32, 128):
                cfg = Spec(inputs="stream", bits=bits, width=width)
                x = rng.uniform(-1, 1, (128, 8)).astype("f")
                p = [rng.normal(size=t).astype("f") for t in [(8, 4), 4, (4, width), width]]
                m = pack(cfg, p, np.arange(width))
                np.testing.assert_array_equal(integer(x, m), score(x, m, True))

    def test_summaries_and_controls(self):
        cfg = json.loads((OUT / "predictor.json").read_text())
        self.assertEqual(cfg["gate"], KEY)
        self.assertEqual(cfg["cost"], cost(Spec(**cfg["model"]["spec"])))
        for actual, ref in zip(summary(), table("summary"), strict=True):
            self.assertEqual({k: str(v) for k, v in actual.items()}, ref)
            self.assertAlmostEqual(actual["gained"] - actual["lost"], actual["net"])
            self.assertAlmostEqual(actual["net"] + actual["fixed"], actual["hit"])
        for r in only(table("windows"), mode="parallel", name="neural"):
            params = {k: r[k] for k in ["window", "seed", "service"]}
            (test,) = only(table("budget"), lanes=32, service_mode="base", **params)
            (abl,) = only(table("ablation"), variant="all", **params)
            for k in ["gained", "lost", "net_ticks", "net"]:
                self.assertEqual(r[k], test[k])
                self.assertEqual(r[k], abl[k])
            (fixed,) = only(
                table("targets"), window=r["window"], service=r["service"], choice="preset"
            )
            self.assertEqual(r["fixed"], fixed["hit"])
