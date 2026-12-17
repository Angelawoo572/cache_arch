"""Small matched streams test IMP accounting without launching simulations."""

import unittest

import numpy as np
from group_trials import SEEDS
from imp_results import aggregate, average, check_imp, compare, geomean_change


class IMPComparison(unittest.TestCase):
    def test_different_hits_even_at_equal_coverage(self):
        original = np.array([1, 1, 1, 1, 1, 0], bool)
        fast = np.array([1, 2, 0, 0, 3, 2])
        imp = np.array([0, 1, 1, 0, 3, 2])
        ml = np.array([1, 0, 0, 2, 3, 0])
        self.assertEqual(
            compare(original, fast, imp, ml),
            dict(gained=2, lost=2, net=0, only_test=1, only_imp=1),
        )

    def test_unmarked_first_use_and_recovery(self):
        original = np.array([1, 1, 1], bool)
        fast = np.array([3, 1, 0])
        imp = np.array([2, 3, 3])
        ml = np.zeros_like(imp)
        score = compare(original, fast, imp, ml)
        self.assertEqual(score, dict(gained=3, lost=0, net=3, only_test=2, only_imp=0))

    def test_shared_port_and_secondary_requests(self):
        row = dict(
            arm="imp16",
            imp_distance=16,
            learned_loads=51,
            load_commits=51,
            imp_reads=64,
            imp_offers=11,
            imp_admitted=5,
            imp_two_way=7,
            imp_two_level=3,
            imp_second_level_sent=2,
            learned_children_sent=7,
            issued_btu_l3=0,
            issued_btu_l2=9,
            issued_btu=9,
        )
        check_imp(row)
        for key, value in [
            ("imp_distance", 32),
            ("imp_admitted", 12),
            ("imp_two_way", 13),
            ("imp_second_level_sent", 8),
            ("issued_btu_l3", 1),
        ]:
            with self.subTest(field=key), self.assertRaises(AssertionError):
                check_imp({**row, key: value})

    def test_geomean_and_pooling(self):
        base = dict(
            cycles=100,
            issued=10,
            supplemental=0,
            useful=9,
            late_issues=1,
            original_misses=50,
            timely=10,
            gained=0,
            lost=0,
            net=0,
            rob_pending=4,
            issue_full=1,
            xlat_hits=9,
            xlat_misses=2,
            xlat_rejected=1,
            xlat_faults=0,
            l2_mshr_blocked_cycles_per_ki=0,
            l3_mshr_blocked_cycles_per_ki=0,
            controller_avg_read_queue=1,
            mean_output_queue=0,
            vs_fast=100,
            dram_fast=0,
            vs_nopf=20,
            vs_imp16=100,
            dram_imp16=10,
            cycles_vs_imp16=-100,
            pending_vs_imp16=1,
            gained_vs_imp16=0,
            lost_vs_imp16=1,
            net_vs_imp16=-1,
            only_imp_vs_imp16=1,
            only_test_vs_imp16=0,
        )
        other = dict(
            base,
            vs_fast=-50,
            vs_imp16=-50,
            cycles_vs_imp16=50,
            issued=90,
            useful=6,
            late_issues=4,
            original_misses=150,
            timely=40,
            dram_imp16="",
        )
        s = aggregate([base, other], ("imp16",))
        self.assertAlmostEqual(s["vs_fast"], 0)
        self.assertAlmostEqual(s["vs_imp16"], 0)
        self.assertEqual(s["wins_vs_imp16"], 1)
        self.assertEqual(s["cycles_vs_imp16"], -50)
        self.assertEqual(s["net_vs_imp16"], -2)
        self.assertEqual(s["accuracy"], 15)
        self.assertEqual(s["timeliness"], 75)
        self.assertEqual(s["coverage"], 25)
        self.assertEqual(s["dram_imp16"], "")
        self.assertEqual(geomean_change([-100, 25]), -100)

    def test_one_deterministic_run_and_complete_seed_sets(self):
        imp = dict(arm="imp16", seed="0", vs_fast=1)
        ml = [dict(arm="root_broad", seed=str(s), vs_fast=i) for i, s in enumerate(SEEDS)]
        baseline, model = list(average([imp, *ml], ("arm",)))
        self.assertEqual(baseline["runs"], 1)
        self.assertEqual(baseline["vs_fast_sd"], "")
        self.assertEqual(model["runs"], len(SEEDS))
        self.assertEqual(model["vs_fast"], (len(SEEDS) - 1) / 2)
        self.assertGreater(model["vs_fast_sd"], 0)
        for rows in ([imp, imp], ml[:-1], ml + [ml[0]]):
            with self.assertRaises(AssertionError):
                list(average(rows, ("arm",)))


if __name__ == "__main__":
    unittest.main()
