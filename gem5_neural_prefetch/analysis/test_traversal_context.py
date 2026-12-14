"""Synthetic tests for causal contexts and multi-line accounting."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import traversal_context as c
from test_traversal_score import CANDIDATE, fake_run, stream


def packed(*ids):
    return sum((ids[i] if i < len(ids) else 65535) << (16*i) for i in range(4))


class ProbeTests(unittest.TestCase):
    def test_hash_masks_flags(self):
        rows = np.array([[0, 0x4a, 0x123456789a, 0x404, 0xaaaa],
                         [9, 0xffffffffffffffff, 10, 0x307, 789]], dtype="<u8")

        def digest(data):
            h = 14695981039346656037
            for b in data.tobytes():
                h = ((h ^ b) * 1099511628211) % 2**64
            return f"{h:016x}"

        stripped = rows[:, 1:4].copy()
        stripped[:, 2] &= 0x3ff
        self.assertEqual(c.hashes(rows), (digest(stripped), digest(rows[:, 4])))

    def test_writer_and_prefix(self):
        block = np.array([[0x101, 1 << 16, packed(), packed(7), 70],
                          [0x102, 0, packed(), packed(9), 90],
                          [0x103, 1 << 16, packed(1, 7), packed(8), 80],
                          [0x104, 1 << 16, packed(7), packed(7), 71]], dtype="<u8")
        pos = np.array([0, 2])
        sem, edge = c.operands(block, pos, np.array([8, 8]))
        self.assertEqual(edge[0], 0)
        self.assertNotEqual(edge[1], 0)
        block[-1] = 0
        block[:, 4] = 0xffff
        s, e = c.operands(block, pos, np.array([8, 8]))
        np.testing.assert_array_equal(sem, s)
        np.testing.assert_array_equal(edge, e)
        # The closest writer of register 7 is now at the same PC.
        block[1, 0] = 0x103
        block[1, 3] = packed(7)
        self.assertFalse(c.operands(block, pos, np.array([8, 8]))[1].any())

    def test_embargo_and_tail(self):
        t = np.arange(20) * 10
        pick, n, cut = c.split_events(t, np.arange(20), 190, 10, 30)
        self.assertEqual(cut, 100)
        self.assertEqual(n, 6)
        self.assertEqual(list(pick), [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15])

    def test_label_order_and_unreachable(self):
        # The first post-trigger issue of line 8 misses the lead budget.
        issue = np.array([100, 140, 115, 101, 102, 120, 165, 112])
        commit = issue + np.array([10, 5, 8, 20, 1, 10, 10, 50])
        lines = np.array([99, 8, 9, 8, 7, 101, 1, 5])
        short, total, (_, offsets, load) = c.labels(
            np.array([100]), np.array([10]), issue, commit, lines, 50, 10)
        self.assertEqual(list(short), [2])
        self.assertEqual(list(total), [2])
        self.assertEqual(list(c.OFFSETS[offsets]), [-1])
        self.assertEqual(list(load), [2])

    def test_capacity_abstention_overlap(self):
        keys = np.r_[np.ones(64, int), 1, 1, 2]
        total = np.r_[np.full(64, 3), 2, 1, 1]
        links = (np.r_[np.repeat(np.arange(64), 3), 64, 64, 65, 66],
                 np.r_[np.tile([1, 2, 3], 64), 1, 3, 1, 1],
                 np.r_[np.zeros(192, int), 1, 2, 1, 3])
        r = c.evaluate(keys, 64, total, links, np.arange(4), 0.01)
        self.assertEqual(r["hits"], 2)
        self.assertEqual(r["distinct_load_hits"], 1)
        self.assertEqual(r["no_prediction_with_targets"], 1)
        self.assertEqual(r["misses"], 2)
        self.assertEqual(r["predicted"], 4)
        self.assertEqual(r["precision"], 0.5)
        self.assertEqual(r["recall"], 0.5)
        empty = c.evaluate(keys, 2, total * 0, (np.array([], int),)*3, np.arange(4), 0.0)
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["precision"])
        self.assertEqual(empty["predicted"], 0)

    def test_paired_capture(self):
        with tempfile.TemporaryDirectory(dir=c.STUDY) as tmp:
            root = Path(tmp)
            n = 3200
            base = fake_run(root, "nopf", n*40+122, ["miss"]*n)
            arm = fake_run(root, CANDIDATE, n*40+122, ["miss"]*n)
            ops = [[0x400000+i, (1 << 16), packed(1), packed(1), 100] for i in range(n)]
            stream(base / "capture", "uop", ops + ops)
            dest = arm / "capture/capture_counts.json"
            metadata = json.loads(dest.read_text())
            metadata["load_value_hash"] = "nopf"
            dest.write_text(json.dumps(metadata))
            def score():
                return {d["context"]: d for d in c.analyze(
                    root, "gap_bc_kron20__o0", CANDIDATE, tap=0, horizon=140, lead=5)}
            table = score()
            self.assertIn("pc_addr_sem_edge_value", table)
            self.assertEqual(table["bias"]["precision"], 1)
            self.assertEqual(table["pc"]["predicted"], 0)
            metadata["load_value_hash"] = "different"
            dest.write_text(json.dumps(metadata))
            self.assertNotIn("pc_addr_sem_edge_value", score())
            metadata["v1_address_hash"] = "different"
            dest.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                score()


if __name__ == "__main__":
    unittest.main()
