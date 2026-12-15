"""Check pointer discovery, trigger causality, first use and distance selection."""

import unittest

import numpy as np
from root_probe import (
    DISTANCES,
    ENTRY,
    LOAD,
    UseIndex,
    estimate,
    image,
    observations,
    published,
    rank,
)


class RootProbeTest(unittest.TestCase):
    def test_observations_use_pointer_width_and_nearby_displacements(self):
        x = np.zeros(8, LOAD)
        x["pc"] = [7, 8, 7, 8, 7, 8, 7, 8]
        x["bytes"][::2] = [8, 4, 8, 8]
        x["value"][::2] = 4096
        x["va"][1::2] = [4100, 4096, 4032, 4092]
        self.assertEqual(observations(x), {(7, 8, 4): 1, (7, 8, -4): 1})

    def test_publication_is_strict_and_works_for_reordered_returns(self):
        x = np.zeros(6, LOAD)
        x["pc"] = [7, 8, 7, 8, 7, 8]
        x["value"][::2] = 4096
        x["va"][1::2] = [4100, 4104, 8192]
        x["commit"] = [10, 12, 20, 22, 30, 32]
        now = np.array([23, 12, 13, 22, 35], dtype="u8")
        offsets = published(x, np.array([0, 2, 4]), 8, 0, now)
        np.testing.assert_array_equal(offsets, [8, 0, 4, 4, 8])

    def test_root_estimate_is_prefix_invariant(self):
        services = np.array([20, 40, 65, 1, 1000])
        np.testing.assert_array_equal(estimate(services)[:3], [20, 25, 35])
        np.testing.assert_array_equal(estimate(services)[:3], estimate(services[:3]))

    def test_immutable_payload_cannot_be_replaced_by_a_future_demand(self):
        x = np.zeros(6, LOAD)
        x["pc"][0], x["value"][0] = 1, 1000
        x["va"][[2, 5]] = [1016, 1008]
        x["value"][[2, 5]] = [2008, 2004]
        args = (x, np.array([2, 5]), {"basepc": "0x1", "base_lag": 2}, np.array([0, 1, 2, 5]))
        self.assertEqual(image(*args), (2, 1000, 2000))
        x["va"][5] += 1
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            image(*args)
        x["va"][5] -= 1
        x["value"][5] = 2012
        with self.assertRaisesRegex(ValueError, "validation"):
            image(*args)

    def test_first_use_includes_splits_ties_and_intervening_other_pcs(self):
        x = np.zeros(5, LOAD)
        x["pc"] = [1, 2, 1, 2, 2]
        x["va"] = [126, 130, 128, 130, 256]
        x["bytes"] = 4
        x["issue"] = [15, 25, 23, 25, 20]
        x["commit"] = [30, 40, 50, 60, 70]
        users = UseIndex(x, 2)
        at = np.array([15, 16, 25, 26, 7, 1, 19], dtype="u8")
        lines = np.array([2, 2, 2, 2, 3, 5, 4], dtype="u8")
        proposals, events = users.next_use(at, lines)
        np.testing.assert_array_equal(proposals, [0, 1, 2, 6])
        np.testing.assert_array_equal(events, [0, 2, 1, 4])

    def test_distance_uses_stall_weight_then_count_then_shorter_distance(self):
        rows = [
            {
                "distance": d,
                "latency": "ewma",
                "transform": 8,
                "timely_ticks": 1,
                "timely_exact": 10,
            }
            for d in DISTANCES
        ]
        self.assertEqual(rank(rows)[1], DISTANCES[0])
        rows[2]["timely_exact"] = 11
        self.assertEqual(rank(rows)[1], DISTANCES[2])
        rows[5].update(timely_ticks=2, timely_exact=1)
        self.assertEqual(rank(rows)[1], DISTANCES[5])

    def test_binary_layout_is_stable(self):
        self.assertEqual(ENTRY.itemsize, 32)
        self.assertEqual([ENTRY.fields[k][1] for k in ENTRY.names], [0, 4, 8, 16, 24, 28])


if __name__ == "__main__":
    unittest.main()
