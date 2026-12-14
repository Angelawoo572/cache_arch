"""No gem5, credentials, network or retained captures required."""
import gzip
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import traversal_matrix as m


class Design(unittest.TestCase):
    def test_registration_and_counts(self):
        for profile, totals in (("smoke", (4, 4)), ("anchor", (160, 32)),
                                ("sweep", (1120, 32)), ("grid", (13000, 32))):
            selected = list(m.windows(profile))
            jobs = list(m.jobs(profile, selected))
            self.assertEqual(len({j.path for j in jobs}), len(jobs))
            self.assertEqual((sum(j.capture for j in jobs),
                              sum(not j.capture for j in jobs)), totals)
            if profile != "smoke":
                self.assertEqual(sum(not w.micro for w in selected), 16)
                self.assertEqual({w.name for w in selected if w.micro},
                                 {"micro_list", "micro_tree", "micro_hash", "micro_csr"})
            for b, names in m.groups(profile):
                self.assertEqual(names[0], m.arm("fast", b=b))
                for name in names:
                    self.assertEqual(m.parameters(name)["budget"], b)
                self.assertTrue(all(name.endswith(f"_b{b}") for name in names))
                self.assertEqual(sum(name.startswith("m9_fast_") for name in names), 1)

    def test_sweep_axes_and_interactions(self):
        table = dict(m.groups("sweep"))
        self.assertEqual(set(table), {0, 1, 2, 4, 8})
        for d in m.DISTANCES:
            self.assertIn(m.arm("all", d=d), table[2])
            self.assertIn(m.arm("step", d=d, h=1), table[2])
        for h in m.DEPTHS:
            self.assertIn(m.arm("all", h=h), table[2])
        for w in m.WIDTHS:
            self.assertIn(m.arm("all", w=w), table[2])
        for b, names in table.items():
            self.assertIn(m.arm("all", b=b), names)
            self.assertIn(m.arm("step", h=1, b=b), names)
        self.assertIn(m.arm("all", d=8, h=3, w=8, b=1), table[1])
        self.assertIn(m.arm("all", d=64, h=1, w=1, b=4), table[4])
        selected = list(m.windows("sweep", "gap_cc_kron20__o40000000"))
        self.assertEqual(len(selected), 1)
        self.assertTrue(all(j.name.endswith("_b0") for j in m.jobs("sweep", selected, 0)))


def stream(out, name, blocks):
    text = ["first_row,rows,byte_offset,compressed_bytes"]
    packed = bytearray()
    first = 0
    for rows in blocks:
        data = gzip.compress(b"".join(rows))
        text.append(f"{first},{len(rows)},{len(packed)},{len(data)}")
        packed.extend(data)
        first += len(rows)
    (out / f"{name}.index.csv").write_text("\n".join(text) + "\n")
    (out / f"{name}.u64le.gz").write_bytes(packed)


class Controls(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name)
        (self.raw / "m9").mkdir()
        (self.raw / "runs").mkdir()
        replacement = patch.multiple(m, RAW=self.raw, RUNS=self.raw / "runs")
        replacement.start()
        self.addCleanup(replacement.stop)
        self.win = m.Window("micro_csr", 0)
        self.meta = dict(inputs="A", simulator="B", window=self.win.key)
        self.job = m.Job(self.win, m.arm("all"))

    def fake_gem5(self, command, log, limit):
        self.assertTrue(limit)
        path = log.parent
        out = path / "m5out"
        out.mkdir()
        w = self.win
        capture = "--capture" in command
        self.assertEqual(capture, "--no-uops" in command)
        arm_name = command[command.index("--arm") + 1]
        info = dict(checkpoint=str(w.checkpoint), warmup_instructions=w.warmup,
                    measured_instructions=w.measure, arm=arm_name)
        if arm_name.startswith("m9_"):
            info.update(prefetchers={"m9": m.parameters(arm_name)}, clock_period_ticks=250)
        (out / "run_info.json").write_text(json.dumps(info))
        (out / "stats.txt").write_text("Begin Simulation Statistics")
        summary = dict(roi_insts=w.measure, s7_rows=4 if capture else 0,
                       s10_rows=int(capture), pressure_samples=1,
                       issued_stride=1, issued_spp=1, issued_btu=1)
        (out / "m9.json").write_text(json.dumps(summary))
        (out / "m9_relations.csv").write_text("producer,consumer,shift,base,bytes\n")
        if capture:
            cap = path / "capture"
            cap.mkdir()
            counts = dict(instructions_before_window=w.warmup,
                          instructions_at_finish=w.measure + w.warmup, enable_tick=1,
                          finish_tick=100, committed_loads=1, v1_address_hash="acbd",
                          rows=dict(cache=0, load_time=1, fill_content=0))
            (cap / "capture_counts.json").write_text(json.dumps(counts))
            for name in counts["rows"]:
                stream(cap, name, [[bytes(72)]] if name == "load_time" else [])
            rows = [struct.pack("<6Q", i * 2000, code, 0, 0, 0, 0)
                    for i, code in enumerate((0x10401, 0x402, 0x410, 0x610))]
            stream(out, "s7", [rows[:2], rows[2:]])
            stream(out, "s10", [[bytes(16)]])
        return 0, 1.5

    def launch(self, job, stub=None):
        runner = SimpleNamespace(CACHE=self.raw, GEM5="fake", launch=stub or self.fake_gem5)
        with patch.dict(sys.modules, np_runs=runner):
            m.launch_one((job, self.meta))

    def test_control_links_and_order(self):
        controls = self.raw / "old"
        controls.mkdir()
        with patch.object(m, "CONTROLS", controls):
            with patch.object(m, "RUNS", controls):
                for name in self.win.conventional:
                    self.launch(m.Job(self.win, name))
            m.references([self.win])
            m.references([self.win])
            for name in self.win.conventional:
                path = m.Job(self.win, name).path
                self.assertTrue(path.is_symlink())
                self.assertEqual(path.resolve(), controls / path.name)
            path.unlink()
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "unexpected control"):
                m.references([self.win])
        wins = list(m.windows("sweep"))
        tasks = list(m.jobs("sweep", wins))
        ordered = m.order_campaign(tasks)
        self.assertCountEqual(tasks, ordered)
        anchor = set(m.jobs("anchor", wins))
        self.assertEqual(set(ordered[:len(anchor)]), anchor)

    def test_partial_retry_and_no_clobber(self):
        with self.assertRaises(ValueError):
            self.launch(self.job, lambda *args, **kwargs: (1, 2))
        self.assertFalse(self.job.path.exists())
        self.assertEqual(len(list((self.raw / "m9").iterdir())), 1)
        self.launch(self.job)
        self.assertEqual(list(m.pending([self.job], {self.win: self.meta})), [])
        with self.assertRaises(ValueError):
            list(m.pending([self.job], {self.win: {**self.meta, "simulator": "changed"}}))
        sentinel = self.job.path / "old"
        sentinel.write_text("intact")
        with self.assertRaises(ValueError):
            self.launch(self.job)
        self.assertEqual(sentinel.read_text(), "intact")
        partial = m.Job(self.win, m.arm("line"))
        partial.path.mkdir()
        with self.assertRaises(FileNotFoundError):
            list(m.pending([partial], {self.win: self.meta}))

    def test_v4_v5_fail_closed(self):
        self.launch(self.job)
        out = self.job.path / "m5out"
        summary = m.read(out / "m9.json")
        m.reconcile_extra(out, summary)
        for key in ("issued_stride", "issued_btu", "issued_spp", "s7_rows", "pressure_samples"):
            with self.assertRaises(ValueError):
                m.reconcile_extra(out, {**summary, key: 123})
        with (out / "s10.u64le.gz").open("ab") as f:
            f.write(b"extra")
        with self.assertRaises(ValueError):
            m.reconcile_extra(out, summary)
        (out / "s7.u64le.gz").write_bytes(b"truncated")
        with self.assertRaises((OSError, ValueError)):
            m.reconcile_extra(out, summary)

    def test_shared_budget_across_blocks_and_sources(self):
        self.launch(self.job)
        out = self.job.path / "m5out"
        summary = m.read(out / "m9.json")
        rows = [struct.pack("<6Q", i * 250, code, 0, 0, 0, 0)
                for i, code in enumerate((0x401, 0x402, 0x410, 0x610))]
        stream(out, "s7", [rows[:2], rows[2:]])
        with self.assertRaisesRegex(ValueError, "shared budget exceeded"):
            m.reconcile_extra(out, summary)
        info = m.read(out / "run_info.json")
        info["prefetchers"]["m9"]["budget"] = 0
        (out / "run_info.json").write_text(json.dumps(info))
        m.reconcile_extra(out, summary)
        with self.assertRaisesRegex(ValueError, "parameters differ"):
            m.check(self.job, self.job.path)

    def test_validation_and_scoring_groups(self):
        queue = list(m.jobs("anchor", [self.win]))
        for job in queue + [m.Job(self.win, name) for name in self.win.conventional]:
            self.launch(job)
        with patch.object(m, "analysis") as analysis, patch.object(m, "resources"), patch("builtins.print"):
            m.validate(queue, [self.win])
            actions = [call.args[1] for call in analysis.call_args_list]
            self.assertEqual(actions.count("same"), 1)
            self.assertEqual(actions.count("intrusion"), 8)
            self.assertEqual(actions.count("reconcile"), 8)
            self.assertEqual(actions.count("storage"), 8)
            analysis.reset_mock()
            m.score(list(m.jobs("sweep", [self.win])), [self.win], self.raw / "summary")
            self.assertEqual(analysis.call_count, 5)
            for call in analysis.call_args_list:
                args = call.args
                ref = args[args.index("--fast") + 1]
                names = args[args.index("--arms") + 1].split(",")
                self.assertIn("fast", names)
                self.assertIn("stride", names)
                self.assertNotIn("bop", names)
                self.assertTrue(all(n.split("_")[-1] == ref.split("_")[-1]
                                    for n in names if n.startswith("m9_")))


if __name__ == "__main__":
    unittest.main()
