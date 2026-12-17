"""Check that one root decision can supervise two exact, distinct consumers."""

import unittest

import numpy as np
from dual_data import BASE, LABELS, MISSING, ROW, pack, paired, sample, summary


def offers():
    rows = np.zeros(5, dtype=ROW)
    rows["ordinal"] = [1, 2, 2, 4, 6]
    rows["lane"] = [2, 1, 2, 1, 1]
    rows["stride"] = 4
    rows["width"] = 4
    rows["x"][:, 6] = 10
    rows["x"][:, 9] = [1, 2, 3, 4, 5]
    rows["split"][-1] = 1
    rows["fanout"] = [2, 2, 2, 2, 1]
    for k in LABELS:
        rows["y"][k + "_slack"] = MISSING
    rows["y"]["fast"][1, 0] = 3
    rows["y"]["fast"][2, 1] = 5
    rows["y"]["fast_slack"][1, 0] = BASE
    rows["y"]["fast_slack"][2, 1] = BASE
    return rows


class SiblingData(unittest.TestCase):
    def test_an_offer_is_not_a_pair(self):
        rows = offers()
        p = paired(rows)
        self.assertEqual(p.tolist(), [[1, 2], [3, -1], [4, -1]])
        cycles = np.arange(10, dtype="u4") * 7
        data = pack(rows, p[:2], 1, cycles, 0, 6)
        self.assertEqual(data["mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(data["x"][:, :, 9].tolist(), [[2, 3], [4, 0]])
        self.assertEqual(data["fast_pending"][0, :, :2].tolist(), [[21, 0], [0, 35]])
        self.assertTrue((data["fast_slack"][1, 1] == MISSING).all())
        s = summary(data, "fast", cycles)
        self.assertEqual((s["both_eligible"], s["different_leads"], s["common_lead"]), (1, 1, 0))
        self.assertEqual(s["pending_cycles"], 56)

    def test_a_target_cannot_cross_the_split(self):
        rows = offers()
        rows["y"]["fast"][2, 1] = 6
        with self.assertRaises(AssertionError):
            pack(rows, paired(rows)[:2], 0, np.zeros(10, dtype="u4"), 0, 6)

    def test_matching_consumers_and_empty_windows(self):
        rows = offers()
        rows["y"]["fast"][2, 0] = 5
        rows["y"]["fast_slack"][2, 0] = BASE
        cycles = np.arange(10, dtype="u4")
        data = pack(rows, paired(rows)[:1], 0, cycles, 0, 6)
        s = summary(data, "fast", cycles)
        self.assertEqual((s["targets"], s["pending_cycles"], s["common_lead"]), (2, 8, 1))
        for split in (0, 1, 2):
            selected, counts = sample(rows[:0], paired(rows[:0]), split, 0, 1)
            empty = pack(rows[:0], selected, 0, cycles, 0, 6)
            self.assertEqual(counts["sampled"], 0)
            self.assertEqual(summary(empty, "fast", cycles)["eligible"], 0)

    def test_sibling_identity_and_strides_must_match(self):
        rows = offers()
        rows["stride"][2] = 8
        with self.assertRaises(AssertionError):
            paired(rows)

    def test_sampling_never_reads_labels_in_calibration(self):
        rows = offers()
        rows["split"] = 1
        p = paired(rows)
        a, counts = sample(rows, p, 1, 3, 2)
        rows["y"]["fast_slack"] = BASE + 1
        b, _ = sample(rows, p, 1, 3, 2)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(counts["extra"], 0)


if __name__ == "__main__":
    unittest.main()
