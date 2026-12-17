"""Sanity checks independent of the running workloads."""

import unittest

import numpy as np
from list_coverage import marked
from list_gate import PRICES, cutoffs
from list_overlap import masks
from list_results import verify


class Evidence(unittest.TestCase):
    def test_split_and_overlap(self):
        events = marked(
            np.array([0, 1, 2, 3]), np.array([5, 12, 4, 3]), np.array([True, True, True, False])
        )
        self.assertEqual(events["marked_l3"], 2)
        self.assertEqual(events["any_mark"], 2)
        self.assertEqual(events["llc_with_private_timely"], 1)
        self.assertEqual(events["llc_with_private_miss"], 1)
        self.assertEqual(events["merged_l2"], 0)
        self.assertEqual(events["all_merged_l2"], 1)
        self.assertEqual(events["merged_l3"], 1)

    def test_same_target_gets_one_vote(self):
        z = np.array([-2, -1, 0, 0, 2, 3, 4, 5])
        ids = np.array([0, 2, 1, 2, 0, 3, 3, 4])
        permit = np.array([True] * 7 + [False])
        eligible = np.ones_like(permit)
        selected = cutoffs(z, eligible, ids, permit)
        for p in PRICES:

            def objective(cut):
                on = permit & (z >= cut)
                return len(set(ids[on]) - {0}) / 4 - p * on.mean(), cut

            self.assertEqual(selected[p], max(range(-2, 7), key=objective))

    def test_overlap(self):
        a, b, ab, base, gap = [(np.arange(32) & (1 << j)) != 0 for j in range(5)]
        m = masks(gap, base, a, b, ab)
        self.assertEqual(m["fast_gap"].sum(), 16)
        self.assertEqual(m["baseline_gap"].sum(), 8)
        self.assertEqual(m["a_only"].sum(), 2)
        self.assertEqual(m["extra_b_only"].sum(), 2)
        self.assertEqual(m["either"].sum(), 2)
        self.assertEqual(m["joint_only"].sum(), 1)
        self.assertEqual(m["no_timely"].sum(), 1)
        self.assertEqual(m["not_retained_together"].sum(), 3)
        self.assertTrue(all(not mask[~gap].any() for mask in m.values()))

    def test_mixed_routing(self):
        row = {
            "roi_insts": 20_000_000,
            "warmup": 5_000_000,
            "ipc": 1,
            "cycles": 20_000_000,
            "period": 1,
            "online_ticks": 20_000_000,
            "placement": "LEAF",
            "ml_root_level": 2,
            "ml_leaf_level": 3,
            "issued_btu": 2,
            "issued_btu_l2": 1,
            "issued_btu_l3": 1,
            "ml_roots_l2": 1,
            "ml_children_l3": 1,
            "learned_roots_sent": 1,
            "learned_children_sent": 1,
        }
        verify(row)
        row.update(ml_children_l3=0, ml_roots_l3=1)
        with self.assertRaises(AssertionError):
            verify(row)
