import unittest

from traversal_trigger_load import ARM, deployment, scenarios


class RateTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"arm": ARM, "workload": "gap_trial", "offset": str(i), "cycles": 1000,
             "instructions": 20000000, "loads": 125, "m9.filled": 2, "m9.untyped_fills": 3,
             "m9.trigger_drops": 90} for i in range(16)
        ]

    def test_exact_capacity_and_additional_fills(self):
        events = list(deployment(self.rows))
        rows = {(r["commit_stride"], r["fill_taps"], r["interval_cycles"]): r
                for r in scenarios(events)}
        self.assertEqual(rows[1, 0, 8]["over_capacity"], 0)
        self.assertEqual(rows[1, 1, 8]["over_capacity"], 16)
        self.assertEqual(rows[0, 1, 8]["max_decisions_per_kc"], 5)
        self.assertEqual(rows[4, 1, 8]["max_decisions_per_kc"], 36.25)

    def test_one_arm_only(self):
        arm = "m9_all_d32_h2_w4_b2"
        mixed = self.rows + [dict(r, arm=arm, loads=45) for r in self.rows]
        subset = list(deployment(mixed, arm))
        self.assertEqual(len(subset), 16)
        self.assertTrue(all(r["arm"] == arm and r["commits_per_kc"] == 45 for r in subset))

    def test_rejects_incomplete_or_duplicate(self):
        for data in (self.rows[:-1], [*self.rows, self.rows[1]]):
            with self.assertRaises(ValueError):
                list(deployment(data))


if __name__ == "__main__":
    unittest.main()
