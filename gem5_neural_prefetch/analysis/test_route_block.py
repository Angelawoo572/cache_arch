import unittest

import numpy as np
from route_block_data import HORIZON, anchors, wait_after
from route_block_fit import reward


class PairedWindows(unittest.TestCase):
    def test_bucket_and_split(self):
        times = np.array([1, 2, HORIZON, HORIZON * 2 - 1, HORIZON * 3])
        offers = np.array([0, 1, 2, 3, 4])
        np.testing.assert_array_equal(anchors(times, offers, 0, 4), [0, 2])
        np.testing.assert_array_equal(anchors(times, offers, 1, 5), [1, 2, 4])
        self.assertEqual(len(anchors(times, offers, 2, 2)), 0)

    def test_outcome_starts_after_trigger(self):
        t = np.array([1, 2, HORIZON, HORIZON + 1, HORIZON * 3])
        p = np.array([0, 8, 11, 13, 18, 24])
        np.testing.assert_array_equal(wait_after(p, t, np.array([0, 1, 2]), 1), [5, 7, 5])

    def test_equal_weight(self):
        wait = np.array([[3.0, 2.0, 1.0], [4.0, 4.0, 4.0], [8.0, 2.0, 4.0]])
        groups = np.array([0, 0, 1])
        best = reward(wait, groups, "best")
        self.assertEqual(best[1].sum(), 0)
        self.assertEqual(best[0, 2], 1)
        self.assertEqual(best[2, 1], 1)
        np.testing.assert_allclose(reward(wait, groups, "advantage").sum(1), [1, 0, 1])
