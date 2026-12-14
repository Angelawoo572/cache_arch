"""S7 physical-line history tests using the same short gzip fixtures as M9 scoring."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import traversal_lifecycle as lc
from test_traversal_score import fake_run, stream, CANDIDATE


def event(tick, line, stage, why=0, physical=True, unit=16):
    return (tick, unit + 256 * stage + 65536 * why, 0, 0,
            line + (2**63 if physical else 0), 0)


def trace(rows):
    return np.array(rows, dtype="<u8").reshape(-1, 6)


class LifecycleTests(unittest.TestCase):
    def test_strict_predecessor_and_lookback(self):
        events = trace([event(3, 100, 9, 2), event(10, 100, 7), event(11, 100, 3),
                        event(11, 100, 4), event(12, 100, 5, unit=2),
                        event(12, 100, 2, 6, physical=False),
                        event(27, 101, 2, 3), event(31, 101, 10, 1),
                        event(33, 101, 10, 2)])
        lines = np.array([100, 100, 100, 100, 100, 101, 101, 101, 101, 101, 102, 102], dtype="<u8")
        issue = np.array([10, 11, 13, 21, 22, 27, 28, 31, 32, 35, 1, -1])
        for size in (1, 2, 3, len(events)):
            chunks = [events[i:i + size] for i in range(0, len(events), size)]
            codes, age, audit = lc.latest(lines, issue, chunks, 1, 40, 2, 5)
            self.assertEqual(codes.tolist(), [521, 7, 4, 4, -2, -1, 770, 770, 266, 522, -1, -3])
            self.assertEqual(age[:5].tolist(), [3.5, 0.5, 1, 5, 5.5])
            self.assertTrue(np.isnan(age[5]))
            self.assertEqual(audit, dict(s7_rows=9, physical_btu_rows=7, virtual_btu_rows=1, btu_issues=1))

    def test_scalar_parity(self):
        rng = np.random.default_rng(0)
        timeline = []
        for tick in sorted(rng.integers(1, 1025, 2500).tolist()):
            state = int(rng.choice([k for k in lc.STATES if k >= 0]))
            timeline.append(event(tick, int(rng.integers(0, 50)), state % 256, state // 256,
                                  bool(rng.integers(0, 2)), int(rng.choice([1, 2, 16, 16]))))
        data = trace(timeline)
        ids = rng.integers(0, 55, 700, dtype=np.uint64)
        times = rng.integers(-1, 1050, len(ids))
        labels, _, _ = lc.latest(ids, times, np.array_split(data, 59), 1, 1024, 2, 91)
        for line, t, label in zip(ids, times, labels):
            expected = -1
            if not 1 <= t <= 1024:
                expected = -3
            else:
                for tick, code, _, _, marker, _ in reversed(timeline):
                    if tick < t and code % 256 == 16 and marker == int(line) + 2**63:
                        expected = code >> 8 if t - tick <= 182 else -2
                        break
            self.assertEqual(label, expected)

    def test_empty_and_bad_stream(self):
        zero = np.zeros(0, dtype=np.int64)
        data = trace([event(1, 2, 3), event(2, 2, 4)])
        codes, _, audit = lc.latest(zero, zero, [data], 1, 2, 1, 1)
        self.assertEqual(len(codes), 0)
        self.assertEqual(audit["btu_issues"], 1)
        codes, _, _ = lc.latest(np.array([1]), np.array([2]), [], 1, 2, 1, 1)
        self.assertEqual(codes.tolist(), [-1])
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            lc.latest(zero, zero, [data[::-1]], 1, 2, 1, 1)
        with self.assertRaisesRegex(ValueError, "unknown physical"):
            lc.latest(zero, zero, [trace([event(1, 3, 99)])], 1, 2, 1, 1)

    def test_gzip_to_csv(self):
        with tempfile.TemporaryDirectory(dir=lc.STUDY) as tmp:
            root = Path(tmp)
            fake_run(root, "nopf", 2000, ["miss", "miss", "miss", "hit1", "miss"])
            run = fake_run(root, CANDIDATE, 1000, ["late", "miss", "hit2", "miss", "miss"])
            folder = run / "m5out"
            rows = [event(50, 200, 4), event(100, 200, 6, 2), event(121, 201, 2, 3),
                    event(122, 201, 2, 4, False), event(130, 201, 5, unit=1),
                    event(150, 202, 7), event(210, 203, 7), event(260, 204, 5)]
            stream(folder, "s7", rows)
            summary = folder / "m9.json"
            summary.write_text(json.dumps(dict(s7_rows=len(rows), issued_btu=1)))
            out = root / "diagnostic.csv"
            argv = ["--runs", tmp, "--window", "gap_bc_kron20__o0", "--arm", CANDIDATE,
                    "--out", str(out)]
            lc.main(argv)
            with out.open() as f:
                report = {r["reason"]: r for r in csv.DictReader(f)}
            self.assertEqual(sum(int(r["residual_loads"]) for r in report.values()), 3)
            self.assertAlmostEqual(sum(float(r["stall_cycles"]) for r in report.values()), 66)
            self.assertEqual(report["issued"]["late_loads"], "1")
            self.assertEqual(report["drop_duplicate_queued"]["miss_loads"], "1")
            self.assertEqual(report["no_prior_physical_match"]["residual_loads"], "1")
            with self.assertRaises(FileExistsError):
                lc.main(argv)
            summary.write_text(json.dumps(dict(s7_rows=len(rows), issued_btu=2)))
            with self.assertRaisesRegex(ValueError, "issue count"):
                lc.main(argv[:-1] + [str(root / "new.csv")])
            with self.assertRaisesRegex(ValueError, "length"):
                list(lc.blocks(folder, len(rows) - 1))


if __name__ == "__main__":
    unittest.main()
