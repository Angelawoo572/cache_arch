"""Check loads, requests and paired wait attribution on a miniature trace."""

import unittest

import numpy as np
from route_coverage import COHORTS, breakdown, delta, partition
from route_decision import check_cohort
from route_results import quality


class Measures(unittest.TestCase):
    def test_wait_can_move_to_another_load(self):
        f = np.array([1, 2, 1, 1, 3, 0, 1], dtype="u1")
        d = np.array([0, 0, 1, 2, 3, 0, 0], dtype="u1")
        y = np.array([0, 2, 0, 3, 0, 1, 0], dtype="u1")
        orig = np.arange(len(y)) < 6
        gap = orig & ((f == 1) | (f == 2))
        ft = np.array([60, 20, 200, 1, 0, 0, 0], dtype="u8")
        dt = np.array([1, 1, 180, 1, 60, 0, 0], dtype="u8")
        yt = np.array([0, 25, 4, 2, 1, 300, 0], dtype="u8")
        stats = partition(gap, d, y, ft, dt, yt, 2)
        self.assertEqual([stats[k] for k in COHORTS], [1, 1, 1, 1, 3])
        self.assertEqual(stats["arm_only_fast_cycles"], 100)
        self.assertEqual(stats["arm_only_arm_cycles"], 2)
        self.assertEqual(stats["outside_arm_cycles"], 150.5)
        self.assertGreater(
            sum(stats[k + "_arm_cycles"] - stats[k + "_fast_cycles"] for k in COHORTS), 0
        )
        q = breakdown(f, y, orig)
        self.assertEqual((q["gained"], q["lost"], q["net"]), (3, 1, 2))
        self.assertEqual(q["gained_from_residual"], 2)
        self.assertEqual(
            delta(gap, d, y), {"strict_open": 2, "strict_gain": 1, "added": 1, "lost": 1}
        )
        d[2] = 3
        self.assertEqual(delta(gap, d, y)["strict_gain"], 0)

    def test_cohort_uses_retired_loads_even_with_neural_path_off(self):
        ctrl = {
            "scope": "window",
            "arm": "fast",
            "loads": "0",
            "load_commits": "40",
            "original_misses": "8",
            "reference_residual": "3",
        }
        ml = dict(ctrl, arm="learned", loads="40", load_commits="40.0")
        check_cohort(ml, ctrl)
        for field in ("load_commits", "original_misses", "reference_residual"):
            with self.assertRaises(AssertionError):
                check_cohort({**ml, field: "1"}, ctrl)

    def test_packet_denominators(self):
        q = quality(8, 3, 1)
        self.assertEqual(q, {"accuracy": 37.5, "match": 50.0, "timeliness": 75.0})
        self.assertEqual(quality(0, 0, 0)["accuracy"], "")
        self.assertEqual(quality(10, 0, 0)["timeliness"], "")
