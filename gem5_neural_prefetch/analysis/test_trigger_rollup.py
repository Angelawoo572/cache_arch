"""Reference cases for split demand credit and independent budget comparisons."""

import unittest

import numpy as np
from trigger_pairs import compare
from trigger_rollup import METRICS, TAPS, A, B, covers, split, summarize


class Coverage(unittest.TestCase):
    def test_different_lines_need_different_heads(self):
        row = {"mask": 1, "other_mask": 32}
        self.assertTrue(covers(row, 63))
        self.assertFalse(covers(row, A))
        self.assertFalse(covers(row, B))
        self.assertEqual(split(row, 63), "mixed")
        self.assertEqual(split(row, TAPS["C"]), "neither")

    def test_both_can_handle_each_line(self):
        row = {"mask": 3, "other_mask": 12}
        self.assertEqual(split(row, 63), "both")
        self.assertEqual(split(row, TAPS["CP"]), "both")
        self.assertEqual(split(row, TAPS["PF"]), "neither")

    def test_gross_and_net(self):
        old = np.array([1, 0, 1, 0], bool)
        new = np.array([0, 1, 1, 0], bool)
        x = compare(old, new, np.array([9, 10, 100, 3]))
        self.assertEqual((x["both"], x["gained"], x["lost"], x["net"]), (1, 1, 1, 0))
        self.assertEqual((x["gained_ticks"], x["lost_ticks"]), (10, 9))

    def test_account_once(self):
        rows = [
            dict(mask=i, other_mask=j, split=i != j, **dict.fromkeys(METRICS, 1))
            for i, j in [(1, 1), (3, 3), (0, 0), (2, 2), (1, 2)]
        ]
        r = summarize(rows, 63)
        self.assertEqual((r["hit_count"], r["a"], r["b"], r["both"], r["mixed"]), (4, 2, 2, 1, 1))
        self.assertEqual(r["weight"], 0.8)


if __name__ == "__main__":
    unittest.main()
