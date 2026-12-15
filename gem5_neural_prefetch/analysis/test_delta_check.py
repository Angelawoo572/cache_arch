"""Set algebra and fixed-timing control checks independent of trace storage."""

import unittest
from collections import defaultdict

from delta_check import COMPARISONS, NAMES, differences, effects


class TestDeltaCheck(unittest.TestCase):
    def test_transform_and_load_are_separate(self):
        # A gain in both Delta variants is independent of the chosen clock.
        delta_only = effects({0b1010: 37, 0b1111: 10})
        self.assertEqual(delta_only["transform"], 37)
        self.assertEqual(delta_only["schedule"], 0)
        # A loss in both high-cost variants comes from the schedule.
        timing_only = effects({0b0011: 19, 0b1111: 10})
        self.assertEqual(timing_only["transform"], 0)
        self.assertEqual(timing_only["schedule"], -19)
        # An isolated interaction is divided equally across both orders.
        interaction = effects({0b1000: 3})
        self.assertEqual(interaction["schedule"], 1.5)
        self.assertEqual(interaction["net"], 3)

    def test_disjoint_and_shared_consumers(self):
        # Each count belongs to exactly one subset of the four outputs.
        cases = {1: 7, 8: 3, 9: 11, 15: 2, 2: 1, 4: 5}
        row = next(differences(cases))
        self.assertEqual((row["before"], row["after"]), (20, 16))
        self.assertEqual((row["gained"], row["lost"]), (3, 7))
        self.assertEqual(row["net"], -4)

    def test_both_paths_sum_to_total(self):
        by_case = {
            (r["start"], r["end"]): r["net"] for r in differences({i: i * i for i in range(1, 16)})
        }
        a, cheap, delayed, end = NAMES
        self.assertEqual(by_case[a, end], by_case[a, cheap] + by_case[cheap, end])
        self.assertEqual(by_case[a, end], by_case[a, delayed] + by_case[delayed, end])

    def test_each_consumer_counted_once(self):
        # Two offers in the first policy hit the same ordinal.
        masks = defaultdict(int)
        for i, reached in enumerate(([1, 1, 2, 3], [1, 3], [1], [1, 4])):
            for j in reached:
                masks[j] |= 1 << i
        bins = defaultdict(int)
        for m in masks.values():
            bins[m] += 1
        summary = list(differences(bins))
        self.assertEqual(len(summary), len(COMPARISONS))
        self.assertEqual(summary[0]["before"], 3)
        self.assertEqual(summary[0]["after"], 2)


if __name__ == "__main__":
    unittest.main()
