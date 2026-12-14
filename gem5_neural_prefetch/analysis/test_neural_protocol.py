"""Decision semantics, chronological permutation and query timing."""

import unittest

import numpy as np
from neural_issuer import choose
from neural_model import Spec, integer, pack
from neural_select import query_ii
from neural_train import shuffle


class Protocol(unittest.TestCase):
    def test_whole_steps_and_cold_padding(self):
        seq = np.zeros((100, 16, 8), np.uint8)
        for i in range(len(seq)):
            n = i % 17
            if n:
                seq[i, -n:, 0] = 1
                seq[i, -n:, 1:] = np.arange(n)[:, None] + np.arange(7)
        ids = np.arange(100, dtype=np.uint32)
        for h in (4, 8, 16):
            mixed = shuffle(seq, ids, h)
            self.assertTrue((seq != mixed).any())
            np.testing.assert_array_equal(mixed[:, :-h], seq[:, :-h])
            np.testing.assert_array_equal(seq[:, :, 0], mixed[:, :, 0])
            for a, b in zip(seq, mixed, strict=True):
                self.assertEqual(sorted(map(tuple, a)), sorted(map(tuple, b)))
            np.testing.assert_array_equal(shuffle(seq[::2], ids[::2], h), mixed[::2])

    def test_distinct_axis_and_joint_thresholds(self):
        scores = {
            (0, 0): (0.6, 400),
            (0, 10): (0.8, 200),
            (5, 0): (0.7, 300),
            (5, 10): (0.7, 190),
            (5, 15): (0.7, 150),
        }
        rows = [
            {
                "gate": "gate",
                "choice": "packed",
                "service": s,
                "utility_cutoff": a,
                "risk_cutoff": b,
                "stall_ticks": 100,
                "hit_ticks": int(hit * 100),
                "reserved": n,
            }
            for (a, b), (hit, n) in scores.items()
            for s in (-1, 128)
        ]
        cuts = {
            r["policy"]: (r["utility_cutoff"], r["risk_cutoff"]) for r in choose(rows, ["gate"])
        }
        self.assertEqual(
            cuts, {"and": (5, 15), "best": (0, 10), "risk": (0, 10), "utility": (5, 0)}
        )

    def test_shared_query_and_equal_bypass_precision(self):
        mlp = Spec("mlp", hidden=8)
        temporal = Spec("tcn", kernel=2, channels=2, depth=2, history=4, hidden=8)
        self.assertEqual(query_ii(21, mlp), query_ii(21, temporal))
        rng = np.random.default_rng(92)
        x = rng.uniform(-1, 1, (80, 21))
        h = rng.normal(size=(len(x), 4, 8))
        base = [rng.normal(size=(21, 8)), np.zeros(8), rng.normal(size=(8, 2)), np.zeros(2)]
        weights = [
            rng.normal(size=(16, 2)),
            np.zeros(2),
            rng.normal(size=(4, 2)),
            np.zeros(2),
            np.pad(base[0], ((0, 2), (0, 0))),
            *base[1:],
        ]
        a = integer(mlp, pack(base, 8, fusion_only=True), x, None, exact=True, fusion_only=True)
        b = integer(temporal, pack(weights, 8), x, h, exact=True)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
