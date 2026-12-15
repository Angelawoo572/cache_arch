"""Pin calendar units, commit provenance, payload masking and offline gap IDs."""

import unittest

import numpy as np
from root_edges import ANSWER, NONE, REQUEST, answers, requests
from root_probe import ENTRY, LOAD, UseIndex


class RootEdgeTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros(5, LOAD)
        self.x["issue"] = [155, 172, 178, 176, 171]
        self.x["service"] = [4, 8, 1, 3, 9]
        self.x["commit"] = [160, 181, 185, 190, 193]
        self.inp = np.zeros(5, ENTRY)
        self.inp["ordinal"] = np.arange(5)
        self.inp["valid"] = [1, 1, 1, 0, 1]
        self.inp["target"] = [100, 101, 102, 103, 104]
        self.inp["service"] = [4, 8, 1, 3, 9]
        self.gate = np.array([1, 1, 0, 1, 0])

    def test_return_tick_order_gate_and_enable(self):
        req, t = requests(self.inp, self.x, self.gate, 0, 10, 174)
        np.testing.assert_array_equal(t, [179, 180, 180])
        np.testing.assert_array_equal(req["ordinal"], [2, 1, 4])
        np.testing.assert_array_equal(req["at"], [2, 2, 2])
        self.assertFalse(req["gate"].any())
        self.assertFalse(req["ewma"].any())

    def test_commit_roundup_root_misses_still_issue(self):
        req, t = requests(self.inp, self.x, self.gate, 8, 10, 174)
        np.testing.assert_array_equal(t, [181, 185, 190, 193])
        np.testing.assert_array_equal(req["at"], [3, 3, 3, 4])
        np.testing.assert_array_equal(req["target"], [101, 102, 0, 104])
        np.testing.assert_array_equal(req["gate"], [1, 0, 1, 0])
        np.testing.assert_array_equal(req["ewma"], [8, 1, 3, 9])

    def test_answer_requires_same_word_byte_horizon_and_strict_time(self):
        x = self.x
        x["pc"] = [5, 7, 8, 7, 8]
        x["flags"] = [2, 0, 1, 0, 1]
        x["va"] = [128, 320, 516, 328, 580]
        x["issue"] = [150, 160, 200, 220, 240]
        x["commit"] = [180, 190, 220, 240, 260]
        x["service"] = [20, 20, 11, 20, 0]
        x["bytes"] = 4
        req = np.zeros(6, REQUEST)
        req["root"] = [320, 320, 320, 320, 328, 328]
        req["target"] = [516, 516, 516, 520, 516, 580]
        ticks = np.array([180, 179, 200, 180, 180, 220], dtype="u8")
        lab = answers(req, ticks, x, UseIndex(x, 8), np.array([0, 2, 4]), 7, 8, 10, 16, 2)
        np.testing.assert_array_equal(lab["id"], [2, NONE, NONE, NONE, NONE, 4])
        np.testing.assert_array_equal(lab["deadline"], [2, 0, 0, 0, 0, 0])

    def test_binary_offsets(self):
        self.assertEqual([REQUEST.itemsize, ANSWER.itemsize], [32, 8])
        self.assertEqual([REQUEST.fields[n][1] for n in REQUEST.names], [0, 4, 8, 16, 24, 28])
        self.assertEqual([ANSWER.fields[n][1] for n in ANSWER.names], [0, 4])


if __name__ == "__main__":
    unittest.main()
