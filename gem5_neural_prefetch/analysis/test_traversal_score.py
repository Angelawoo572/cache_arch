"""Directed tests using tiny, synthetic S2/S4/S6 captures in the project temp area."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import traversal_score as score
from np_streams import EV_FILL, EV_HIT, EV_MISS, F_HWPF, F_PREFETCHED

CANDIDATE = "m9_all_d64_h2_w4_b0"


def stream(folder, name, rows):
    raw = gzip.compress(np.asarray(rows, dtype="<u8").tobytes())
    (folder / f"{name}.u64le.gz").write_bytes(raw)
    (folder / f"{name}.index.csv").write_text(
        "first_row,rows,byte_offset,compressed_bytes\n" + f"0,{len(rows)},0,{len(raw)}\n"
    )


def fake_run(root, arm, cycles, results):
    run = root / f"gap_bc_kron20__o0__{arm}"
    capture = run / "capture"
    out = run / "m5out"
    capture.mkdir(parents=True)
    out.mkdir()
    n = len(results)
    timing, events, loads = [], [], []
    for i, result in enumerate(results):
        seq = 1000 * cycles + i   # order, not sequence number, is the cross-arm key
        line = 200 + i
        start = 100 + i * 40
        loads.append((i, 0x400000 + i, line * 64, 4, 777))
        timing.append((seq, line * 64, start, start, start, start + 24, start + 2, start + 25, 1))

        def event(level, kind, flags=0, delay=0):
            events.append((start + delay, (kind << 4) | level | flags, line, line, seq, 0))

        if result in ("hit1", "split"):
            event(1, EV_HIT, F_PREFETCHED)
        if result != "hit1":
            event(1, EV_MISS)
            if result in ("miss", "late", "split"):
                event(2, EV_MISS, delay=5)
                if result == "late":
                    event(2, EV_FILL, F_HWPF, delay=10)
            else:
                event(2, EV_HIT, F_PREFETCHED if result == "hit2" else 0, 5)

    stream(capture, "load_time", timing)
    stream(capture, "cache", events)
    if arm == "nopf":
        stream(capture, "load", loads)
        edges = np.full((n, 10), np.iinfo(np.uint64).max, dtype="<u8")
        edges[:, 0] = np.arange(n)
        edges[:, 1] = 0
        edges.tofile(capture / "edges.u64le")
    info = dict(arm=arm, binary="fixture", args="", checkpoint="test", caches={}, o3_sizes={},
                clock_period_ticks=1, measured_instructions=20_000_000, warmup_instructions=5_000_000)
    (out / "run_info.json").write_text(json.dumps(info))
    counts = dict(enable_tick=1, finish_tick=1+cycles, instructions_at_finish=25_000_000,
                  instructions_before_window=5_000_000, committed_loads=n, committed_uops=2*n,
                  v1_address_hash="fixed", load_value_hash=arm, rows=dict(load_time=n, cache=len(events)))
    (capture / "capture_counts.json").write_text(json.dumps(counts))
    (out / "stats.txt").write_text(
        "simInsts 700\n---------- Begin Simulation Statistics ----------\n"
        "simInsts 20002000\nboard.memory.mem_ctrl.readBursts 199\n"
        "board.memory.mem_ctrl.dram.readBursts 190\nboard.memory.mem_ctrl.dram.dramBytesRead 12160\n"
        "board.memory.mem_ctrl.dram.dramBytesWritten 1280\n"
        "board.cache_hierarchy.l2.blockedCycles::no_mshrs 17\n"
        "board.cache_hierarchy.l1d.prefetcher.pfIssued 31\n"
        "board.processor.cores.core.mmu.dtb.rdMisses 42\n"
    )
    return run


class History(unittest.TestCase):
    def test_full_address_pair(self):
        # Distinct first lines which alias if truncated to 32 bits.
        lines = np.array([1, 7, 1 + 2**32, 7, 1, 7], dtype=np.uint64)
        load = dict(pc=np.arange(len(lines)), vaddr=lines * 64)
        rel = dict(derived=np.zeros(len(lines), dtype=bool))
        classes = score.mechanism_classes(load, rel, np.ones(len(lines), dtype=bool))
        np.testing.assert_array_equal(classes["repeat"], [0, 0, 0, 0, 0, 1])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=score.STUDY)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_end_to_end(self):
        fake_run(self.root, "nopf", 2000, ["miss"] * 6)
        fake_run(self.root, "fast", 1200, ["hit1", "hit2", "late", "miss", "other", "miss"])
        run = fake_run(self.root, CANDIDATE, 1000, ["late", "hit2", "hit2", "hit1", "hit1", "split"])
        (run / "m5out/m9.json").write_text('{"queue_full":4,"translation_requests":10}')
        (run / "m5out/m9_relations.csv").write_text(
            "producer,consumer,shift,base,bytes\n"
            f"{0x404411},{0x4043ca},3,{0x82ac70},4\n"
            f"{0x404411},{0x4043ca},3,{0x82ac70},8\n"
        )
        path = self.root / "score"
        argv = ["--only", "gap_bc_kron20__o0", "--arms", CANDIDATE, "--runs",
                str(self.root), "--out", str(path)]
        score.main(argv)
        with (path / "windows.csv").open() as f:
            nopf, ref, arm = list(csv.DictReader(f))
        self.assertEqual(nopf["original_misses"], "6")
        self.assertEqual(ref["timely"], "2")
        self.assertEqual(ref["legacy_timely"], "1")
        self.assertEqual(arm["timely"], "4")
        self.assertEqual(arm["late"], "1")
        self.assertEqual(arm["miss"], "1")
        self.assertEqual(arm["gained"], "3")
        self.assertEqual(arm["lost"], "1")
        self.assertEqual(arm["net"], "2")
        self.assertAlmostEqual(float(arm["net_share"]), 2/6)
        self.assertAlmostEqual(float(arm["residual_coverage"]), 2/3)
        self.assertEqual(arm["gained_from_other"], "1")
        self.assertEqual(arm["residual_new"], "1")
        self.assertEqual(arm["same_value_hash"], "False")
        self.assertEqual(arm["same_address_hash"], "True")
        self.assertAlmostEqual(float(arm["ipc_ratio_vs_fast"]), 1.2)
        self.assertEqual(float(arm["stats_instructions"]), 20_002_000)
        self.assertEqual(float(arm["dram_read_bursts"]), 190)
        self.assertEqual(float(arm["dram_bytes"]), 13440)
        self.assertEqual(float(arm["l2_mshr_blocked_cycles"]), 17)
        self.assertEqual(float(arm["dtb_rdMisses"]), 42)
        self.assertEqual(arm["l1d_pfUnused"], "")
        self.assertEqual(arm["m9.queue_full"], "4")
        self.assertEqual(arm["m5_top_keys_matched"], "1")
        with (path / "mechanisms.csv").open() as f:
            groups = [row for row in csv.DictReader(f)
                      if row["arm"] == CANDIDATE and row["kind"] == "partition"]
        self.assertEqual(sum(int(row["residual_now"]) for row in groups), 2)
        self.assertEqual(sum(int(row["net"]) for row in groups), 2)
        with (path / "relations.csv").open() as f:
            detected = [row for row in csv.DictReader(f) if row["detected"] == "True"]
        self.assertEqual([r["observed_widths"] for r in detected], ["4|8"])
        with self.assertRaises(FileExistsError):
            score.main(argv)

    def test_fitted_site_and_matched_control(self):
        ref = "m9_fast_d64_h2_w4_b2"
        trial = "m9_fill_d64_h2_w4_b2"
        n = 48
        run = fake_run(self.root, "nopf", 10_000, ["miss"] * n)
        fake_run(self.root, ref, 9000, ["other", "miss"] * (n // 2))
        candidate = fake_run(self.root, trial, 8500, ["other", "late"] * (n // 2))
        (candidate / "m5out/m9_relations.csv").write_text(
            "producer,consumer,shift,base,bytes\n256,512,2,8388608,4\n"
        )
        fake_run(self.root, "bop", 8000, ["hit1"] * n)
        loads = []
        edges = np.full((n, 10), np.iinfo(np.uint64).max, dtype="<u8")
        edges[:, 0] = np.arange(n)
        edges[:, 1] = 0
        for i in range(0, n, 2):
            value = i * i + 1
            loads.extend([(i, 0x100, 0x1000 + 2*i, 4, value),
                          (i+1, 0x200, 0x800000 + 4*value, 4, 99)])
            edges[i+1, 1:4] = [1, i, 1]
        stream(run / "capture", "load", loads)
        edges.tofile(run / "capture/edges.u64le")
        path = self.root / "score"
        score.main(["--fast", ref, "--only", "gap_bc_kron20__o0", "--arms", trial + ",bop",
                    "--runs", str(self.root), "--out", str(path)])
        with (path / "sites.csv").open() as f:
            row, = [r for r in csv.DictReader(f) if r["arm"] == trial]
        self.assertEqual(row["producer_pc"], "0x100")
        self.assertEqual(row["consumer_pc"], "0x200")
        self.assertEqual(row["shift"], "2")
        self.assertEqual(row["base"], "0x800000")
        self.assertEqual(row["detected"], "True")
        self.assertEqual(row["residual_persistent"], "24")
        self.assertEqual(row["value_other_page"], "24")
        self.assertEqual(row["late"], "24")
        with (path / "windows.csv").open() as f:
            metrics = {r["arm"]: r for r in csv.DictReader(f)}
        self.assertEqual(metrics[trial]["best_matched_control"], ref)
        self.assertEqual(metrics["bop"]["same_budget"], "False")
        self.assertEqual(metrics["bop"]["ipc_ratio_vs_best_matched"], "")

    def test_bad_pair(self):
        a = score.Snapshot(fake_run(self.root, "nopf", 1000, ["miss"]), "nopf")
        b = score.Snapshot(fake_run(self.root, "fast", 900, ["hit1"]), "fast")
        b.counts["v1_address_hash"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "V1"):
            b.verify(a)
        del b.counts["v1_address_hash"]
        b.verify(a)
        b.paddr[0] += 1
        with self.assertRaisesRegex(ValueError, "V1"):
            b.verify(a)
        b.info["checkpoint"] = "different"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            b.verify(a)

    def test_empty_and_negative(self):
        ref = np.array([0, 1, 0])
        arm = np.array([1, 0, 2])
        empty = score.changes(np.zeros(3, dtype=bool), ref, arm)
        self.assertIsNone(empty["late_share"])
        self.assertIsNone(empty["residual_coverage"])
        self.assertIsNone(empty["net_share"])
        negative = score.changes(np.ones(3, dtype=bool), ref, arm)
        self.assertEqual(negative["net"], -1)
        self.assertEqual(negative["lost"], 2)

    def test_budgets(self):
        capped = "m9_step_d16_h1_w1_b2"
        score.check_budgets([capped, "bop"], "m9_fast_d64_h2_w4_b2")
        with self.assertRaisesRegex(ValueError, "budget"):
            score.check_budgets([capped], "fast")
        with self.assertRaisesRegex(ValueError, "fast-only"):
            score.check_budgets([capped], capped)

    def test_source_timing(self):
        arm = SimpleNamespace(t_data=np.array([22, 43, 90, 150]),
                              t_issue=np.array([0, 23, 45, -1]), period=1,
                              latency=np.array([22, 20, 45, 0]),
                              stall=np.array([1., 2., 3., 4.]),
                              outcome=np.array([3, 2, 1, 2]))
        nopf = SimpleNamespace(original=np.ones(4, dtype=bool))
        lab = np.array([0, 1, 1, 1]), {}, np.array([-1, 0, 1, 1])
        row = score.mechanisms({}, lab, nopf, arm, arm)[1]
        self.assertEqual(row["median_value_slack"], 1.5)
        self.assertEqual(row["stall_slack_below_latency"], 5)
        self.assertEqual(row["value_targets_with_timing"], 2)


if __name__ == "__main__":
    unittest.main()
