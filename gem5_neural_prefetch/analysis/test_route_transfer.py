"""Synthetic folds and descriptor checks independent of gem5 traces."""

import unittest
from unittest.mock import patch

import numpy as np
import route_transfer as transfer
from route_data import ROWS


class Transfer(unittest.TestCase):
    def test_graphs_stay_together(self):
        windows = ["gap_bfs_kron20__o0", "gap_bfs_urand20__o0", "gap_cc_kron20__o0"]
        samples = []
        inputs = {}
        for i, w in enumerate(windows):
            for split in (0, 1):
                samples.append({"head": "local", "window": w, "rows": 1, "split": split})
                row = np.zeros(1, ROWS)
                row["split"], row["target"] = split, i + 1
                inputs[f"local_{i}_{split}.npy"] = row
        with (
            patch.object(transfer, "EARLY", windows),
            patch.object(transfer, "read", return_value=samples),
            patch.object(transfer.np, "load", side_effect=lambda path: inputs[path.name]),
        ):
            tr, dev, test = transfer.fold("local", "bfs")
            self.assertEqual(tr["target"].tolist(), [3])
            self.assertEqual(dev["target"].tolist(), [3])
            self.assertEqual(test["target"].tolist(), [1, 2])
            inputs["local_2_1.npy"]["target"] = 0
            with self.assertRaisesRegex(ValueError, "no calibration targets"):
                transfer.fold("local", "bfs")

    def test_held_queries_do_not_set_cuts(self):
        y = np.array([2, 2, 7, 0])
        z = np.array([2, 3, 1, -1])
        cuts = {"middle": 2}
        r = transfer.held_metrics(y, z, cuts)
        self.assertEqual(r["held_middle_admit"], 2)
        self.assertEqual(r["held_middle_reach"], 1)
        self.assertEqual(r["held_middle_recall"], 0.5)
        for size in [0, len(z)]:
            r = transfer.held_metrics(np.zeros(size, int), z[:size], cuts)
            self.assertEqual(r["held_ap"], "")
            self.assertEqual(r["held_middle_recall"], "")

    def test_only_two_gate_images_and_thresholds_change(self):
        before = [
            "a",
            "b",
            "c",
            "list1",
            "2",
            "2",
            "1",
            "0",
            "route1",
            "1",
            "0",
            "1",
            "2",
            "local",
            "42",
            "child",
            "-7",
            "off",
            "0",
        ]
        after = transfer.substitute(before, ["local2", 8, "child2", -12])
        want = [
            "a",
            "b",
            "c",
            "list1",
            "2",
            "2",
            "1",
            "0",
            "route1",
            "1",
            "0",
            "1",
            "2",
            "local2",
            "8",
            "child2",
            "-12",
            "off",
            "0",
        ]
        self.assertEqual(after, want)
