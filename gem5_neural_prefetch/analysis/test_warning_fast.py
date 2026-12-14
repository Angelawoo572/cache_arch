"""Causal checks for combined prefetch coverage and M9 history."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import warning_fast
import warning_levels
import warning_timing
import numpy as np


class CombinedTests(unittest.TestCase):
    def test_fixed_random_uses_tie_fraction(self):
        score, tau, coin = warning_levels.train([], "first", 32, "random")
        p = score(np.empty((10, 0)))
        tie = np.arange(10) / 10
        selected = (p > tau) | ((p == tau) & (tie < coin))
        np.testing.assert_array_equal(np.flatnonzero(selected), [0])

    def test_first_gap_uses_earliest_eligible_commit(self):
        data = {
            "first_steps": np.array([8, 7, 5, 3, 2, 1, 0, 33]),
            "valid32": np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype=bool),
            "history": np.array([[0], [1], [0], [0], [0], [0], [0], [0]]),
            "first_id": np.array([8, 8, 8, 8, 10, 11, -1, 50]),
            "first_lead": np.array([500, 300, 144, 100, 0, 143, 200, 250]),
            "first_weight": np.array([9, 9, 9, 9, 5, 2, 0, 1]),
        }
        values = warning_timing.first_gap_timing(data, 32)
        total = next(warning_timing.summarize("test", values))
        self.assertEqual(total["targets"], 3)
        self.assertEqual(total["issued"], 1)
        self.assertEqual(total["short"], 1)
        self.assertEqual(total["possible"], 1)
        self.assertEqual(total["possible_weight"], 9)

    def test_pressure_and_coverage_are_different(self):
        # Only three L2 demand requests. The last arrives too late to be
        # available at this commit. A write is not a load miss.
        timing = np.zeros((6, 9), np.uint64)
        timing[:, 0] = np.arange(1, 7)
        timing[:, 7] = 20
        cache = np.array(
            [
                [10, 34, 0, 0, 1, 0],
                [10, 34, 0, 0, 2, 0],
                [21, 34, 0, 0, 3, 0],
                [9, 34 | 1024, 0, 0, 4, 0],
            ],
            np.uint64,
        )
        s7 = np.array(
            [
                [10, 1 | (6 << 8) | (2 << 16), 0, 0, 0, 1],
                [10, 2 | (6 << 8) | (2 << 16), 0, 0, 0, 4],
                [11, 1 | (6 << 8) | (1 << 16), 0, 0, 0, 5],
                [11, 2 | (6 << 8) | (1 << 16), 0, 0, 0, 6],
                [21, 2 | (6 << 8) | (2 << 16), 0, 0, 0, 6],
            ],
            np.uint64,
        )

        class Cap:
            rows = len(cache)

            def stream(self, name):
                return self

            def read(self, a, b):
                return cache[a:b]

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "m5out").mkdir()
            (run / "m5out/m9.json").write_text(json.dumps({"s7_rows": len(s7)}))
            with patch.object(warning_fast, "blocks", return_value=[s7]):
                flags = warning_fast.feedback(Cap(), run, timing)
            np.testing.assert_array_equal(flags, [3, 1, 0, 2, 4, 8])
            np.testing.assert_array_equal((flags & 3) != 0, [1, 1, 0, 1, 0, 0])

    def test_replay_is_prefix_invariant(self):
        n = 1200
        load = np.zeros((n, 5), np.uint64)
        t = np.zeros((n, 9), np.uint64)
        t[:, 7] = np.arange(n) * 8
        ix = np.arange(n, dtype=np.int64)
        load[:, 1] = np.where(ix % 2, 53, 71)
        load[:, 3] = 4
        load[:, 4] = (ix * ix) % 997
        load[1::2, 2] = 4096 + load[0::2, 4] * 8
        load[::2, 2] = 32768 + ix[::2] * 4
        flags = np.zeros(n, np.uint8)
        flags[:3] = [4, 2, 8]
        with tempfile.TemporaryDirectory() as folder:
            sim = warning_fast.ROOT.parents[1] / "sim/np_ext"
            src = Path(warning_fast.__file__).with_name("warning_history.cc")
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-I",
                    sim,
                    src,
                    "-o",
                    Path(folder) / "history.so",
                ],
                check=True,
            )
            with patch.object(warning_fast, "ROOT", Path(folder)):
                before = warning_fast.replay(load, t, flags, ix, 1)
                load[701:, 4] = 0
                flags[701:] = 3
                after = warning_fast.replay(load, t, flags, ix, 1)
            self.assertTrue(np.any(before[:, 12]))
            self.assertEqual(before[2, 4], 1)
            self.assertEqual(before[2, 5], 1)
            np.testing.assert_array_equal(before[:701], after[:701])


if __name__ == "__main__":
    unittest.main()
