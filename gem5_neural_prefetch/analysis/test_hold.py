"""Controls must use equal doses and keep both counterfactuals distinct."""

import unittest
from unittest.mock import patch

import numpy as np
from hold_design import matched
from hold_results import request_changes, summarize
from hold_trials import PRIMARY, keys
from producer_trials import keys as producer_keys
from retirement_cohorts import CATEGORIES, count, partition


class Readiness(unittest.TestCase):
    def test_pending_partition(self):
        original = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)
        fast = np.array([1, 2, 1, 0, 3, 0, 2, 2])
        ml = np.array([0, 1, 3, 1, 0, 0, 0, 2])
        ids = partition(original, fast, ml)
        self.assertEqual(
            [CATEGORIES[i] for i in ids],
            ["recovered", "both_late_or_miss", "other_unresolved", "lost",
             "outside", "outside", "outside", "both_late_or_miss"],
        )
        changes = np.array([8, 2, -1, -9, 0, 0, 1, -5])
        np.testing.assert_array_equal(count(ids, changes), [8, -3, -1, -9, 1])
        self.assertEqual(count(ids).sum(), len(original))

    def test_matching(self):
        pc = np.array([10, 10, 10, 10, 10, 11, 11, 11, 11, 20])
        service = np.array([2, 2, 3, 4, 3, 4, 5, 5, 7, 9])
        advantage = np.array([5, 7, 6, 7, 8, 3, 2, 9, 8, 1])
        group = np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 1], bool)
        left, right, dose = matched(np.arange(len(pc)), pc, service, advantage, group)
        self.assertEqual(len(left), 3)
        self.assertTrue(group[left].all() and not group[right].any())
        np.testing.assert_array_equal(pc[left], pc[right])
        np.testing.assert_array_equal(dose, np.minimum(advantage[left], advantage[right]))
        for a in (service, advantage):
            np.testing.assert_array_equal(np.floor(np.log2(a[left])), np.floor(np.log2(a[right])))
        for ids in (np.array([], int), np.flatnonzero(group)):
            self.assertTrue(all(len(v) == 0 for v in matched(ids, pc, service, advantage, group)))

    def test_unique(self):
        which = [k for p in ("pair", "confirm", "observe", "repeat") for k in keys(p)]
        self.assertEqual(len(which), len(set(which)))
        for model, s, w, c in which:
            if c in PRIMARY:
                self.assertIn((model, s, w, "observe"), which)
                self.assertIn(("fast", 0, w, "observe"), which)
        for p in ("early", "later"):
            jobs = list(producer_keys(p))
            self.assertEqual(len(jobs), len(set(jobs)))
            self.assertEqual(len({s for a, s, w in jobs if a == "replay"}), 1)
            if p == "later":
                self.assertEqual({a for a, s, w in jobs}, {"replay"})

    def test_later_requests(self):
        base = {
            "arm": "root_broad",
            "issued_btu": 6,
            "issued_stride": 3,
            "issued_spp": 4,
            "used_btu": 4,
            "late_btu": 1,
            "issue_full": 0,
            "dram_bytes": 768,
            "learned_roots_sent": 2,
            "learned_children_sent": 4,
        }
        delayed = dict(base, issued_btu=5, learned_local_sent=1, learned_children_sent=2)
        change = request_changes(delayed, base)
        self.assertEqual(change["delta_issued_btu"], -1)
        self.assertEqual(change["delta_children_sent"], -2)
        self.assertEqual(change["delta_local_sent"], 1)
        with self.assertRaises(AssertionError):
            request_changes(dict(delayed, issued_btu=7), base)

    def test_paired(self):
        entries = []
        for k, extra in (("restore", 4), ("reverse", 1)):
            for w in ("X", "Y"):
                entries.append(
                    {
                        "model": "fixed",
                        "case": k,
                        "seed": "1",
                        "window": w,
                        "baseline": 20,
                        "changed": 20 + extra,
                        "elapsed": extra,
                        "applied_cycles": 12,
                        "consumer_links": 0,
                        "child_issue_delta": 0,
                    }
                )
        with patch("hold_results.write") as out:
            summarize(entries)
        rows = out.call_args.args[-1]
        suite = [r for r in rows if r["scope"] == "all"]
        self.assertEqual(suite[0]["elapsed"], 6)
        self.assertEqual(suite[0]["case"], "restore_minus_reverse")


if __name__ == "__main__":
    unittest.main()
