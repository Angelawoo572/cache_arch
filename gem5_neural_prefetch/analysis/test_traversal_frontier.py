import unittest

import numpy as np

from traversal_fields import Relation
from traversal_frontier import bounds, direct, plans


class Frontier(unittest.TestCase):
    def test_direct_against_unpacked_search(self):
        rng = np.random.default_rng(221)
        lines = rng.integers(0, 1500, 160)
        commit = rng.integers(0, 5, 160).cumsum()
        when = rng.integers(15, 350, 80)
        earliest = when - rng.integers(0, 30, 80)
        targets = rng.integers(0, 1500, 80)
        for thin in (1, 4, 16):
            want = np.full((2, len(when)), -1)
            for i, (line, lo, end) in enumerate(zip(targets, earliest, when)):
                for j in range(0, len(commit), thin):
                    if not lo <= commit[j] < end:
                        continue
                    if 0 < abs(lines[j] - line) <= 64:
                        want[0, i] = max(want[0, i], end-commit[j])
                    if line//64 in (lines[max(0, j-15):j+1]//64):
                        want[1, i] = max(want[1, i], end-commit[j])
            got = direct(lines, commit, targets, earliest, when, thin)
            np.testing.assert_array_equal(got, want)

    def test_prev_load_even_if_non_residual(self):
        va = np.array([7, 8, 7, 7, 9])
        issue = np.array([13, 15, 10, 13, 24])
        lo = bounds(va, issue, issue > 0, np.array([0, 3, 4]), 7)
        np.testing.assert_array_equal(lo, [11, 14, 17])

    def test_field_earliest_in_range(self):
        rows = np.zeros((5, 11), dtype=np.uint64)
        rows[:, 0] = [10, 14, 16, 20, 25]
        rows[:, 3] = [7, 7, 8, 7, 9]
        rule = Relation(5, 6, 0, 3, 0, 8, 19)
        lines = np.array([0, 0, 1, 1, 9], dtype=np.uint64)
        when, start = np.array([14, 24, 16, 30, 25]), np.array([10, 15, 10, 17, 10])
        got = plans(rows, [rule], lines, start, when, 10)
        np.testing.assert_array_equal(got, [4, 8, -1, 5, -1])
        np.testing.assert_array_equal(plans(rows, [], lines, start, when, 10), [-1]*5)


if __name__ == "__main__":
    unittest.main()
