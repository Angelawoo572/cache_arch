"""Exercise the fixed-work campaign and gem5 statistics parser without a simulator."""

import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import online_runs as runs

DUMP = """---------- Begin Simulation Statistics ----------
simInsts 1002001
simTicks 999999999
board.memory.mem_ctrl.readBursts 199
board.memory.mem_ctrl.dram.readBursts 100
board.memory.mem_ctrl.dram.writeBursts 19
board.memory.mem_ctrl.dram.dramBytesRead 6400
board.memory.mem_ctrl.dram.dramBytesWritten 1216
board.processor.cores.core.mmu.dtb.rdMisses 25
board.cache_hierarchy.l2.blockedCycles::no_mshrs 204
board.cache_hierarchy.l3.demandMshrHits::total 4
---------- End Simulation Statistics ----------
"""


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=runs.RAW)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.study = root / "study"
        self.configs = self.study / "measurement/online/configs"
        self.configs.mkdir(parents=True)
        self.weight = self.study / "weights.txt"
        self.weight.write_text("first\n")
        (self.configs / "A.txt").write_text("a weights.txt 0\n")
        self.window = "gap_bfs_kron20__o30000000"
        spec = runs.REGISTRY["gap_bfs_kron20"]
        args = shlex.split(spec["args"])
        for p in (
            root / spec["binary"],
            root / args[args.index("-f") + 1],
            self.study / "raw/checkpoints/gap_bfs_kron20/cpt_30000000/m5.cpt",
            root / "gem5.opt",
        ):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        env = patch.dict(os.environ, GEM5_BIN=str(root / "gem5.opt"))
        env.start()
        self.addCleanup(env.stop)
        paths = patch.multiple(runs, STUDY=self.study, RAW=self.study / "raw", CONFIGS=self.configs)
        paths.start()
        self.addCleanup(paths.stop)

    def request(self, arm):
        return runs.request(self.window, arm, 250000, 1000000)

    def test_campaign(self):
        self.assertEqual(len(runs.windows()), 8)
        self.assertEqual(runs.windows("gap_bfs_kron20"), [self.window])
        self.assertEqual(runs.arms(), ["fast", "conventional", "step", "A"])
        self.assertEqual(runs.arms("m9_fast_d32_h1_w1_b2,A"), ["fast", "A"])
        self.assertRaises(ValueError, runs.windows, "gap_bfs_kron20__o0")
        self.assertRaises(ValueError, runs.arms, "missing")

    def test_commands(self):
        for arm in runs.arms():
            job = self.request(arm)
            cmd = runs.command(job, self.study / "raw")
            self.assertNotIn("--capture", cmd)
            self.assertEqual("--neural-config" in cmd, arm == "A")
            args = shlex.split(cmd[cmd.index("--args") + 1])
            self.assertTrue(Path(args[args.index("-f") + 1]).is_absolute())
            self.assertEqual(
                job["mode"],
                {"step": "m9_step_d32_h1_w4_b2", "conventional": "m9_all_d32_h2_w4_b2"}.get(
                    arm, "m9_fast_d32_h1_w1_b2"
                ),
            )

    def output(self, directory, work=1000000):
        d = directory / "m5out"
        d.mkdir()
        info = {
            "arm": runs.CONTROLS["fast"],
            "warmup_instructions": 250000,
            "measured_instructions": 1000000,
            "clock_period_ticks": 250,
        }
        m9 = {"online_ticks": 125000000, "roi_insts": work, "learned_accepted": 48}
        (d / "m9.json").write_text(json.dumps(m9))
        (d / "run_info.json").write_text(json.dumps(info))
        (d / "stats.txt").write_text(DUMP.replace("1002001", "100") + DUMP + DUMP)

    def test_exact_commit_roi(self):
        self.output(self.study)
        r = runs.read_run(self.request("A"), self.study)
        self.assertEqual(r["cycles"], 500000)
        self.assertEqual(r["ipc"], 2)
        self.assertEqual(r["learned_accepted"], 48)
        self.assertEqual(r["stats_extra_insts"], 2001)
        self.assertEqual(r["dram_read_bursts"], 100)
        self.assertEqual(r["dram_write_bursts"], 19)
        self.assertEqual(r["dram_bytes"], 7616)
        self.assertEqual(r["l2_mshr_blocked_cycles"], 204)
        self.assertEqual(r["l3_mshr_hits"], 4)
        self.assertEqual(r["dtb_rdMisses"], 25)

    def test_wrong_roi(self):
        self.output(self.study, work=999999)
        self.assertRaises(ValueError, runs.read_run, self.request("A"), self.study)
        d = self.study / "m5out/stats.txt"
        d.write_text(DUMP.split("End Simulation")[0])
        self.assertRaises(ValueError, runs.stats, d, 1000000)

    def fake_run(self, cmd, cwd, **_):
        self.assertEqual(cwd, self.study)
        directory = Path(next(t for t in cmd if t.startswith("--outdir=")).split("=", 1)[1]).parent
        self.output(directory)
        return 0

    def test_matching_reuse(self):
        with patch.object(runs.subprocess, "call", side_effect=self.fake_run) as launch:
            a = runs.run(self.request("A"), "test")
            self.assertEqual(a, runs.run(self.request("A"), "test", summary_only=True))
            self.weight.write_text("replacement")
            self.assertRaises(FileNotFoundError, runs.run, self.request("A"), "test", True)
            b = runs.run(self.request("A"), "test")
            self.assertNotEqual(a["run"], b["run"])
            self.assertEqual(launch.call_count, 2)

    def test_matched_ratios(self):
        rows = [
            {
                "window": w,
                "arm": a,
                "cycles": 1000 / ipc,
                "ipc": ipc,
                "dram_bytes": 10,
                "dram_bytes_per_ki": 10,
            }
            for w, a, ipc in [
                ("gap_bc_x", "fast", 1),
                ("gap_pr_x", "fast", 2),
                ("gap_bc_x", "A", 2),
                ("gap_pr_x", "A", 1),
            ]
        ]
        totals = {(r["arm"], r["scope"]): r for r in runs.summarize(rows)}
        self.assertAlmostEqual(totals["A", "all"]["ipc_vs_fast_pct"], 0)
        self.assertAlmostEqual(totals["A", "no_pr"]["ipc_vs_fast_pct"], 100)
        self.assertEqual(totals["A", "all"]["wins_vs_fast"], 1)


if __name__ == "__main__":
    unittest.main()
