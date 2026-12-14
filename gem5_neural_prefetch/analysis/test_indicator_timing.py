import unittest

import numpy as np
from indicator_data import HEADER
from indicator_timing import baseline, eligible, folds, timing_score


class Timing(unittest.TestCase):
    def test_complete_horizon_and_visible_stream(self):
        a = np.zeros(4, dtype=HEADER)
        a["tick"] = [0, 1, 100, 101]
        a["stream"] = [0, 1, 2, 3]
        np.testing.assert_array_equal(eligible(a, 200, 2, 50), [False, True, True, False])

    def test_reference_slack(self):
        y = np.array([[151, 128], [152, 128], [162, 128], [161, 128]])
        taps = np.array([0, 1, 2, 2])
        scores = timing_score(y, taps, {"decision": 16, "translation": 3})
        np.testing.assert_array_equal(scores, [0, 0, 0, -1])

    def test_last_gap_service_uses_tap_median_when_cold(self):
        y = np.array([[2, 31], [3, 20], [7, 200], [4, 21]])
        z = np.zeros((2, 32), np.uint16)
        z[:, 0] = [0, 2]
        z[1, 22] = 25
        np.testing.assert_array_equal(
            baseline(np.array([0, 1, 2, 0]), y, z, True), [[3, 26], [7, 25]]
        )

    def test_all_graphs_of_target_kernel_removed(self):
        names = [
            f"gap_{algo}_{graph}__o{offset}"
            for algo in ("u", "v")
            for graph in ("one", "two")
            for offset in (0, 1)
        ]
        for kind, tr, te in folds(names):
            self.assertTrue(all(w.endswith("__o0") for w in tr))
            self.assertTrue(all(w.endswith("__o1") for w in te))
            if kind == "kernel":
                self.assertFalse({w.split("_")[1] for w in tr} & {w.split("_")[1] for w in te})


if __name__ == "__main__":
    unittest.main()
