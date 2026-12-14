#!/usr/bin/env python3
"""Directed tests for S8. Temporary captures remain in the project, then expire."""
import csv
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from traversal_fields import Relation, ResidualIndex, field_values, profile, score
from np_streams import EV_FILL, EV_MISS

HERE = Path(__file__).resolve().parent


def build_profile():
    n = 256
    load = np.zeros((n, 5), dtype="<u8")
    load[:, 0] = np.arange(n)
    load[:, 1] = np.tile([10, 20], n // 2)
    load[:, 3] = 4
    load[::2, 4] = 16000 + np.arange(n // 2) * 16
    load[::2, 2] = 0x100000 + np.arange(n // 2) * 4
    load[1::2, 2] = 0x200000 + (load[::2, 4] << 2)
    edges = np.full((n, 10), 2**64 - 1, dtype="<u8")
    edges[:, 0] = np.arange(n)
    edges[:, 1] = np.arange(n) % 2
    edges[1::2, 2] = np.arange(0, n, 2)
    edges[1::2, 3] = 1
    return load, edges


def write_fixture(root):
    load, edges = build_profile()
    n = len(load)
    for arm in ("nopf", "fast"):
        path = root / "raw" / "runs" / ("gap_directed__o0__" + arm)
        capture = path / "capture"
        capture.mkdir(parents=True)
        (path / "m5out").mkdir()
        (path / "m5out" / "run_info.json").write_text('{"clock_period_ticks":1}')
        t = np.zeros((n, 9), dtype="<u8")
        t[:, 0] = np.arange(n) + 1
        t[:, 1] = load[:, 2]
        t[:, 4] = 1000 + 100 * np.arange(n)
        t[:, 5] = t[:, 4] + 16
        t[:, 7] = t[:, 4] + 24
        s8 = np.zeros((n // 2, 11), dtype="<u8")
        s8[:, 0] = t[1::2, 4] - 15
        s8[:, 1] = load[::2, 2] >> 6
        s8[:, 3] = load[::2, 4]
        s6 = np.zeros((n, 6), dtype="<u8")
        s6[::2, 0] = s8[:, 0]
        s6[::2, 1] = 2 | (EV_FILL << 4)
        s6[::2, 2] = s8[:, 1]
        s6[1::2, 0] = t[1::2, 4]
        s6[1::2, 1] = 2 | (EV_MISS << 4)
        s6[1::2, 2] = t[1::2, 1] >> 6
        s6[1::2, 4] = t[1::2, 0]
        streams = {"load_time": t, "cache": s6, "fill_content": s8}
        if arm == "nopf":
            streams["load"] = load
            edges.tofile(capture / "edges.u64le")
        counts = {"committed_uops": n, "enable_tick": 900, "finish_tick": 27000}
        (capture / "capture_counts.json").write_text(json.dumps(counts))
        for name, data in streams.items():
            content = gzip.compress(data.tobytes())
            (capture / (name + ".u64le.gz")).write_bytes(content)
            (capture / (name + ".index.csv")).write_text(
                "first_row,rows,byte_offset,compressed_bytes\n"
                f"0,{len(data)},0,{len(content)}\n")


class Fields(unittest.TestCase):
    def test_prefix(self):
        raw, edges = build_profile()
        load = dict(zip(("uop", "pc", "vaddr", "size_flags", "value"), raw.T))
        bank = profile(load, edges, 64, 4)
        self.assertEqual(bank, [Relation(10, 20, 1, 2, 0x200000, 4, 32)])
        raw[64:] = 999
        edges[64:] = 777
        self.assertEqual(bank, profile(load, edges, 64, 4))
        edges[23, 2] = 23
        with self.assertRaises(ValueError):
            profile(load, edges, 64, 4)

    def test_width_endian(self):
        rows = np.zeros((1, 11), dtype="<u8")
        rows[0, 3] = 0x1122334455667788
        for w, value in [(1, 0x88), (2, 0x7788), (4, 0x55667788), (8, 0x1122334455667788)]:
            fields = field_values(rows, w)
            self.assertEqual(fields.shape, (1, 64 // w))
            self.assertEqual(fields[0, 0], value)

    def test_time_and_line_boundaries(self):
        index = ResidualIndex(np.array([7, 7, 7, 9, 8, 11, 12], dtype="<u8"),
                              np.array([15, 20, 10, 20, 24, 11, 9]),
                              np.array([19, 23, 11, 29, 31, 18, 13]), 0, 80)
        lines = np.array([[7, 8, 9, 10, 11, 12, 13]] * 2, dtype="<u8")
        # Strictly later, exact lead boundary, commit past horizon, unknown and expired lines.
        self.assertEqual(index.label(lines, np.array([10, 15]), 20, 5).tolist(),
                         [[2, 0, 2, 0, 1, 0, 0], [2, 2, 2, 0, 0, 0, 0]])
        self.assertEqual(index.label(lines, np.array([10, 15]), 20, 6)[0, 0], 1)
        # Empty residuals still generate negatives for every field.
        no = np.array([], dtype=np.int64)
        self.assertFalse(ResidualIndex(no, no, no, 0, 80).label(lines, np.array([10, 15]), 20, 5).any())

    def test_negatives_embargo_and_page_backoff(self):
        rows = np.zeros((7, 11), dtype="<u8")
        rows[:, 0] = [5, 10, 20, 40, 60, 70, 99]
        rows[:, 1] = [0, 64, 64, 64, 128, 192, 192]
        rows[:, 3] = 7 * 64
        rel = Relation(10, 20, 1, 0, 0, 8, 40)
        index = ResidualIndex(np.array([7, 7], dtype="<u8"),
                              np.array([21, 75]), np.array([22, 77]), 0, 100)
        out = score(rows, [rel], index, 10, 60, 100, 20, 10, batch=1)
        self.assertEqual(out["test_fills_unseen_page"], 2)
        self.assertEqual(out["embargo_and_tail_fills"], 2)
        self.assertEqual(out["scores"]["named"]["fit_positive"], 2)
        self.assertEqual(out["scores"]["lead"]["fit_positive"], 1)
        self.assertEqual(out["scores"]["lead"]["test_positive"], 1)
        self.assertEqual(out["scores"]["lead"]["test_fields"], 16)
        for row in out["scores"].values():
            self.assertAlmostEqual(row["bits_relation_offset"], row["bits_relation_offset_page"])
        changed = rows.copy()
        changed[4:, 3] = 0
        after = score(changed, [rel], index, 10, 60, 100, 20, 10)
        self.assertEqual(after["scores"]["named"]["test_positive"], 0)
        self.assertEqual(after["bank"][0]["named"]["fit_positive_by_offset"],
                         out["bank"][0]["named"]["fit_positive_by_offset"])
        expected = -(2 * math.log2(3 / 18) + 14 * math.log2(15 / 18)) / 16
        self.assertAlmostEqual(out["scores"]["named"]["bits_prior"], expected)

    def test_brute_force_labels(self):
        rng = np.random.default_rng(47)
        raw = rng.integers(0, 20, 128, dtype=np.uint64)
        issue = rng.integers(10, 200, 128)
        commit = issue + rng.integers(1, 10, 128)
        targets = ResidualIndex(raw, issue, commit, 10, 210)
        lines = rng.integers(0, 25, (200, 8), dtype=np.uint64)
        ticks = rng.integers(10, 170, 200)
        y = targets.label(lines, ticks, 40, 10)
        for tick, candidates, row in zip(ticks, lines, y):
            for line, label in zip(candidates, row):
                keep = (raw == line) & (issue > tick)
                pairs = sorted(zip(issue[keep], commit[keep]))
                expected = 0
                if pairs and pairs[0][1] <= tick + 40:
                    expected = 1 + int(pairs[0][0] - tick >= 10)
                self.assertEqual(label, expected)

    def test_bitmap_and_empty_bank(self):
        rows = np.zeros((2, 11), dtype="<u8")
        rows[:, 0] = [20, 60]
        rows[:, 3] = 512
        rel = Relation(1, 2, 3, -6, 0x1000, 4, 20)
        targets = ResidualIndex(np.array([65], dtype="<u8"), np.array([75]), np.array([76]), 0, 100)
        result = score(rows, [rel], targets, 10, 50, 100, 20, 15)
        self.assertEqual(result["scores"]["lead"]["test_positive"], 1)
        self.assertEqual(result["scores"]["lead"]["test_fields"], 16)
        self.assertEqual(score(rows, [], targets, 10, 50, 100, 20, 15)["scores"], {})

    def test_cli(self):
        scratch = Path(os.environ.get("TMPDIR", HERE.parent / "raw" / "tmp"))
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            root = Path(d)
            write_fixture(root)
            args = [sys.executable, str(HERE / "traversal_fields.py"), "--lead", "10", "--horizon", "80"]
            env = dict(os.environ, GEM5_STUDY=d)
            proc = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = root / "measurement" / "traversal" / "m4_s8"
            window = json.loads((out / "gap_directed__o0__fast.json").read_text())
            self.assertEqual(window["s6_l2_data_fills"], 128)
            self.assertEqual(window["scores"]["lead"]["test_fields"], 64 * 16)
            self.assertEqual(window["scores"]["lead"]["test_positive"], 64)
            with (out / "summary.csv").open() as f:
                summary = list(csv.DictReader(f))
            self.assertEqual(len(summary), 2)
            self.assertLess(float(summary[0]["bits_relation_offset"]), float(summary[0]["bits_prior"]))
            retry = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertIn("exists", retry.stderr)
            self.assertNotEqual(retry.returncode, 0)


if __name__ == "__main__":
    unittest.main()
