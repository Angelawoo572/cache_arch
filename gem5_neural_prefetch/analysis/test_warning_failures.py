import unittest

import numpy as np
from warning_failures import PATTERNS, history, patterns


class FailureTests(unittest.TestCase):
    def test_commit_order_and_pc_isolation(self):
        lines = np.array(
            [[10, 1], [9, 11], [8, 12], [7, 22], [7, 23], [6, 33], [17, 39], [18, 90]]
        ).ravel()
        types = patterns(np.tile([1, 2], 8), lines)
        self.assertEqual([PATTERNS[i] for i in types[:8]], ["cold"] * 8)
        self.assertEqual(
            [PATTERNS[i] for i in types[8:]],
            [
                "same_line",
                "alternating",
                "regular",
                "alternating",
                "stable_break",
                "irregular",
                "irregular",
                "irregular",
            ],
        )

    def test_repeats_do_not_license_a_stable_break(self):
        seq = np.array([4, 4, 4, 4, 9, 8, 7])
        self.assertEqual(patterns(np.ones(len(seq)), seq).tolist(), [0, 1, 1, 1, 0, 0, 0])

    def test_s7_consumer_and_prior_handoff(self):
        def event(tick, unit, stage, why, line, seq=0):
            return [tick, unit + (stage << 8) + (why << 16), 0, 0, (1 << 63) | line, seq]

        stream = np.array(
            [
                event(10, 1, 9, 1, 7),
                event(10, 2, 9, 3, 8),
                event(20, 2, 4, 8, 10),
                event(20, 2, 4, 0, 9),
                event(21, 2, 6, 1, 7, 100),
                event(23, 1, 6, 1, 8, 102),
                event(23, 2, 6, 1, 8, 101),
                event(24, 1, 6, 2, 9, 102),
            ],
            dtype=np.uint64,
        )
        source, absent = history(
            [stream[:4], stream[4:]],
            np.arange(100, 105),
            np.array([7, 8, 9, 9, 8]),
            np.array([10, 19, 20, 21, 9]),
            10,
        )
        self.assertEqual(source.tolist(), [2, 2, 0, 0, 0])
        self.assertEqual(absent.tolist(), [False, True, True, False, False])


if __name__ == "__main__":
    unittest.main()
