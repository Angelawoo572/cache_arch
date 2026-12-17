"""Check that score conversion and threshold selection use the intended units."""

import unittest

import numpy as np
from indicator_data import fast_metrics
from indicator_sweep import choose, compact_profiles, profiles
from indicator_train import metrics, quantize, scores, tree_data
from sklearn.tree import DecisionTreeRegressor


class GateTests(unittest.TestCase):
    def test_archived_issuer_fields(self):
        row = {"gaps": 9, "onset": 2, "valid32": 1}
        archived = dict(row, d32=4, packed_d32_ticks=37, hit_d32=3)
        self.assertEqual(fast_metrics(archived), row)
        self.assertEqual(fast_metrics(row), row)

    def test_ties(self):
        y = np.array([0, 1, 1, 0])
        q = np.array([0, 128, 128, 128], dtype=np.uint8)
        ap, brier = metrics(y, q)
        self.assertAlmostEqual(ap, 2 / 3)
        self.assertAlmostEqual(brier, np.mean((q / 255 - y) ** 2))
        self.assertEqual(metrics(y * 0, q)[0], 0)

    def test_service_disagreement(self):
        y = np.zeros((4, 8), dtype=int)
        y[:, 1:3] = [[0, 0], [0, 1], [1, 0], [6, 1]]
        t = scores(y, np.zeros((4, 2)), np.zeros((4, 2)))
        np.testing.assert_array_equal(quantize(t["blend"]), [0, 128, 128, 255])
        np.testing.assert_array_equal(t["lanes"], [0, 0, 0.25, 1])
        np.testing.assert_array_equal(t["robust"], [0, 0, 0, 1])

    def test_integer_splits(self):
        data = np.array([[0, 0, 1], [0, 0, 2], [0, 0, 5], [0, 0, 64]])
        target = np.array([[1, 0], [1, 0], [0, 0], [0, 1]])
        model = DecisionTreeRegressor(random_state=0).fit(data[:, [2]], target)
        nodes = tree_data(model, [2])
        for value in range(100):
            i = 0
            while nodes[i][0] >= 0:
                left, right, feature, cut = nodes[i][:4]
                self.assertEqual(feature, 2)
                i = left if value <= cut else right
            np.testing.assert_array_equal(nodes[i][4:], quantize(model.predict([[value]])[0]))

    def test_calibration(self):
        rows = []
        for t, a, b, n in [(1, 2, 4, 8), (8, 4, 2, 4), (16, 0, 5, 2)]:
            for ticks in (a, b):
                rows.append(
                    {
                        "gate": "test",
                        "width": "1",
                        "cutoff": t,
                        "packed_ticks": ticks,
                        "stall_ticks": 6,
                        "reserved": n,
                    }
                )
        self.assertEqual(choose(rows)[0]["cutoff"], 8)

    def test_config(self):
        for build in (profiles, compact_profiles):
            rows = [s.split() for s in build(None)]
            self.assertTrue(all(len(r) == 9 and 0 < int(r[2]) <= 255 for r in rows))
            self.assertEqual(len(rows), len({r[0] for r in rows}))


if __name__ == "__main__":
    unittest.main()
