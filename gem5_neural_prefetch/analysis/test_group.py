"""Directed tests for the independent profile and fill replay."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from group_fanout import projection
from group_profile import apply, fit, labels, signals
from group_traces import ENGINE
from group_trials import WORK


class GroupLabels(unittest.TestCase):
    def test_demand_cohort_and_unknown(self):
        out = labels(
            np.array([32, 33, 34, 33, 35, 2, 34]),
            np.array([0, 0, 1, 0, 0, 0, 3]),
            np.array([0, 2, 0, 0, 0, 0, 1]),
        )
        self.assertEqual(out.tolist(), [0, 1, 2, 3, 4, 4, 4])
        k = np.array([1, 1, 3, 4, 5, 1, 6])
        self.assertEqual(
            apply(fit(k, out), np.array([1, 2, 3, 4, 5, 7])).tolist(), [3, 4, 2, 3, 4, 4]
        )

    def test_shared_field_projection_uses_disjoint_ordinals(self):
        r = np.zeros((12, 10), dtype="<u8")
        r[:, 3] = np.arange(12) + 2
        r[:, 4] = [4] * 5 + [8] * 7
        parent = np.arange(12, dtype="u4")
        parent[-1] = parent[-2]  # two later reads from one element
        r[1:, 1] = 1098 + 8 * r[parent[1:] - 1, 3]
        r[7, 1] += 4  # held-out error
        r[8, 4] = 0
        counts, roots, first = projection(r, np.arange(1, 12), parent, 4)
        self.assertEqual((counts["train_hits"], counts["shift"], counts["base"]), (4, 3, hex(1098)))
        self.assertEqual((counts["test"], counts["hits"]), (6, 5))
        self.assertEqual(roots.tolist(), [4, 5, 7, 9])
        self.assertEqual(first.tolist(), [5, 6, 8, 10])

    def test_steps_follow_only_prior_same_pc(self):
        r = np.zeros((6, 10), dtype="<u8")
        r[:, 0] = [3, 5, 3, 3, 5, 3]
        r[:, 1] = [128, 256, 192, 192, 128, 448]
        self.assertEqual(signals(r)[-1].tolist(), [128, 128, 1, 0, 66, 3])


class CaptureReplay(unittest.TestCase):
    def run_replay(self, demands, fills):
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root = Path(tmp)
            np.asarray(demands, dtype="<u8").tofile(root / "d")
            np.asarray(fills, dtype="<u8").tofile(root / "f")
            subprocess.run(
                [ENGINE, root / "d", root / "f", "2", "1", "1", root / "out"],
                check=True,
                capture_output=True,
            )
            return np.fromfile(root / "out", "u1").reshape(-1, 2).tolist()

    def test_cold_lru_and_equal_timestamps(self):
        d = [(30, 64, 1), (20, 64, 0), (20, 64, 0), (0, 0, 0), (43, 128, 1)]
        f = [(10, 65), (20, 66), (22, 67), (41, 133)]
        self.assertEqual(self.run_replay(d, f), [[3, 3], [1, 1], [0, 0], [0, 0], [5, 5]])
        self.assertEqual(self.run_replay([(15, 64, 1)], [(10, 66), (11, 129)]), [[2, 0]])
        self.assertEqual(self.run_replay([(15, 64, 1)], [(15, 66)]), [[0, 0]])

    def test_shared_line_across_groups(self):
        d = [(20, 64, 0), (21, 64, 1)]
        self.assertEqual(self.run_replay(d, [(10, 68)]), [[4, 4], [4, 0]])
