"""Ordering, censoring, warning and service-time contracts for M10."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
from warning_extract import native_rows, prefix_index, program_order, runlength, shift
from warning_metrics import count, first, known, precision_area, priority_order


class TriggerTests(unittest.TestCase):
    def test_commit_ties_and_pre_roi(self):
        t = np.zeros((4, 9), np.uint64)
        t[:, 7] = [8, 10, 10, 20]
        np.testing.assert_array_equal(prefix_index(t, np.array([1, 10, 11, 21])), [-1, 0, 2, 3])

    def test_stream_boundary(self):
        group = np.array([0, 0, 1, 1, 1, 1, 2])
        match = np.array([1, 1, 1, 0, 1, 1, 0], bool)
        np.testing.assert_array_equal(runlength(match, group), [1, 2, 1, 0, 1, 2, 0])
        np.testing.assert_array_equal(shift(match, 1, group), [0, 1, 0, 1, 0, 1, 0])

    def test_one_isolated_break_and_repeat(self):
        # A repeat does not advance native Stride. A new PC has no prior step.
        load = np.zeros((5, 5), np.uint64)
        timing = np.zeros((5, 9), np.uint64)
        timing[:, 0] = np.arange(1, 6)
        timing[:, 4] = [5, 15, 25, 35, 45]
        load[:, 1] = [7, 7, 7, 7, 9]
        load[:, 2] = [64, 128, 128, 384, 500]
        raw = np.array(
            [
                [10, 1, 7, 64, 0, 64, 6, 13, 64, 7, 4, 128, 0],
                [20, 2, 7, 128, 64, 64, 7, 13, 64, 7, 4, 192, 0],
                [30, 3, 7, 128, 128, 64, 7, 13, 64, 7, 0, 0, 0],
                [40, 4, 7, 384, 128, 64, 7, 13, 64, 6, 4, 448, 0],
                [50, 5, 9, 512, 448, 64, 7, 13, 64, 7, 4, 576, 0],
            ],
            dtype=np.int64,
        )
        base = NS(original=np.ones(5, bool))
        arm = NS(period=1, outcome=np.full(5, 2), stall=np.ones(5), latency=np.ones(5))
        x, d, stats = native_rows(raw, timing, load, base, arm, arm)
        self.assertEqual(stats["native_breaks"], 1)
        self.assertEqual(stats["repeated"], 1)
        np.testing.assert_array_equal(d["steps"], [2, 1, 0])
        np.testing.assert_array_equal(known(d, 8), [True, True, False])
        np.testing.assert_array_equal(d["lead"], [25, 15, 0])
        a, g = count(d, 8, np.ones(3, bool), 1)
        self.assertEqual((a["hits"], a["distinct"], a["useful"]), (2, 1, 1))
        self.assertEqual(g[0], 0)
        # Changing a future address changes the label but not the two inputs.
        raw[3, 3:6] = 192, 128, 64
        raw[3, 11] = 256
        x2, _, stats = native_rows(raw, timing, load, base, arm, arm)
        self.assertEqual(stats["native_breaks"], 0)
        for k in x:
            np.testing.assert_array_equal(x[k][:2], x2[k][:2])

    def test_early_means_before_issue(self):
        d = {
            "steps": np.array([2, 1, 1, 1, 1]),
            "gap": np.ones(5, bool),
            "table_gap": np.zeros(5, bool),
            "target_id": np.array([1, 1, 2, 3, 4]),
            "lead": np.array([144, 143, 0, -1, 1]),
            "stall": np.array([9, 9, 11, 7, 1]),
            "service": np.ones(5) * 128,
            "tick": np.array([3, 4, 8, 9, 10]),
            "issue": np.array([147, 147, 8, 8, 11]),
        }
        s, _ = count(d, 2, np.ones(5, bool), 1)
        self.assertEqual((s["hits"], s["distinct"], s["stall"], s["room144"]), (3, 2, 10, 1))
        self.assertEqual(s["stall144"], 9)
        self.assertEqual(s["service_room"], 1)
        self.assertEqual(len(first(np.zeros(5, bool), d)), 0)

    def test_ties_are_one_threshold(self):
        y = np.array([0, 0, 1, 1], bool)
        score = np.ones(4)
        order = priority_order(score, np.array([1.0, 0.5, 0.2, 0.7]))
        self.assertEqual(precision_area(y, score, order), 0.5)

    def test_virtual_stride_can_survive_native_break(self):
        load = np.array([[0, 5, 64], [1, 8, 128], [2, 5, 128], [3, 5, 192]], np.uint64)
        timing = np.array([[0, 192], [0, 800], [0, 256], [0, 64]], np.uint64)
        kept, same, known_pc = program_order(load, [3], np.array([64]), np.array([192]), timing)
        self.assertTrue(known_pc[0] and kept[0] and not same[0])


if __name__ == "__main__":
    unittest.main()
