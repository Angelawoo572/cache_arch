"""Synthetic scorer rows, including partial and overlapping M9 reports."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import traversal_rollup as m


def fixture(win="gap_pr_kron20", offset=0, b=2, cycles=800, byte_count=10000):
    ref = m.arm_name("fast", b=b)

    def base(arm):
        row = dict(workload=win, offset=offset, arm=arm, reference=ref, budget=m.design(arm)[4],
                   instructions=2000, cycles=1000, ipc=2.0, stats_instructions=4000, loads=300,
                   uops=2500, original_misses=100, timely=20, late=10, miss=40, other=30, gained=0,
                   lost=0, net=0, gained_from_residual=0, gained_from_other=0, reference_residual=50,
                   residual_now=50, residual_persistent=50, residual_new=0, residual_stall_cycles=150,
                   dram_bytes=10000, dtb_rdAccesses=100, dtb_rdMisses=2)
        if arm == "nopf":
            row.update(timely=0, late=0, miss=100, other=0, lost=20, net=-20, residual_now=100,
                       residual_new=50)
        if arm.startswith("m9_"):
            row.update({"m9." + key: v for key, v in dict(
                pressure_samples=200, btu_q_sum=10, full_l2_samples=10, issued_btu=0, issued_stride=50,
                issued_spp=20, xlat_misses=0, xlat_hits=0, hop_0=0, hop_1=0, hop_2=0, hop_3=0).items()})
        return row

    candidate = base(m.arm_name(b=b))
    candidate.update(cycles=cycles, ipc=2000 / cycles, timely=22, late=11, miss=38, other=29,
                     gained=3, lost=1, net=2, gained_from_residual=2, gained_from_other=1, residual_now=49,
                     residual_persistent=48, residual_new=1, dram_bytes=byte_count)
    candidate.update({"m9.issued_btu": 5, "m9.hop_1": 5, "m9.xlat_misses": 8, "m9.xlat_hits": 24,
                      "m9.s7_rows": 40})
    return [base("nopf"), base("fast"), base(ref), candidate]


def diagnostics(row):
    mech = dict(row, kind="partition", mechanism="none", reference_residual_stall=150, residual_stall=150, now_late_stall=20,
                now_miss_stall=130)
    history = dict(window=m.rowkey(row)[0], arm=row["arm"], lookback_cycles=1024, reason="issued",
                   residual_loads=49, late_loads=11, miss_loads=38, stall_cycles=150, late_stall_cycles=20,
                   miss_stall_cycles=130, btu_issues=5, s7_rows=40)
    return mech, history


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"

    def folder(self, tag, rows, diag=None):
        path = self.root / tag
        path.mkdir()
        m.write_csv(path / "windows.csv", rows)
        if diag:
            for name, row in zip(("mechanisms", "lifecycle"), diag):
                m.write_csv(path / (name + ".csv"), [row])
        return path

    def read(self, name):
        with (self.out / (name + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_partial_axes_overlap_and_missing(self):
        a = fixture()
        b = fixture(offset=100, cycles=1600, byte_count=None)
        first = self.folder("a", a + b, diagnostics(a[-1]))
        third = fixture(b=4, cycles=700)
        extra = [dict(a[-1], arm=m.arm_name("step", h=1)),
                 dict(a[-1], arm=m.arm_name(d=4), cycles=400, ipc=5)]
        second = self.folder("b", a + third + extra + fixture("micro_stride") + fixture("micro_hash"))
        m.main([str(first), str(second), "--out", str(self.out)])
        self.assertEqual(len(self.read("per_window")), 22)
        grouped = {(r["cohort"], r["arm"]): r for r in self.read("grouped")}
        g = grouped["gap", m.arm_name()]
        self.assertEqual(g["windows"], "2")
        self.assertEqual(g["net_total"], "4")
        self.assertEqual(g["ipc_wins"], "1")
        self.assertAlmostEqual(float(g["ipc_ratio_vs_fast_gmean"]), math.sqrt(1.25 * .625))
        self.assertEqual(float(g["issued_btu_per_ki_mean"]), 2.5)
        self.assertEqual(float(g["dtb_rdAccesses_per_ki_mean"]), 25.0)
        self.assertEqual(float(g["xlat_miss_share_mean"]), .25)
        self.assertEqual(float(g["full_l2_share_mean"]), .05)
        self.assertEqual(float(g["btu_q_mean"]), .05)
        self.assertEqual(g["dram_bytes_ratio_vs_fast_gmean"], "")
        self.assertIn(("stride_control", m.arm_name()), grouped)
        self.assertIn(("micro", m.arm_name()), grouped)
        axes = {(r["cohort"], r["axis"], r["point"]): r for r in self.read("axes")}
        self.assertIn(("gap", "one_link_distance", "64"), axes)
        self.assertEqual(axes["gap", "all_distance", "4"]["paired_windows"], "1")
        self.assertEqual(float(axes["gap", "all_distance", "4"]["ipc_ratio_vs_axis_default_gmean"]), 2)
        self.assertAlmostEqual(float(axes["gap", "all_budget", "4"]["ipc_ratio_vs_axis_default_gmean"]), 8 / 7)
        self.assertEqual({r["kind"] for r in self.read("diagnostics")}, {"S7", "partition"})
        old = [r for r in self.read("controls") if r["cohort"] == "gap" and r["arm"] == "fast"]
        self.assertEqual([r["windows"] for r in old], ["2"])
        self.assertIn("联合启动", (self.out / "README.md").read_text())
        with self.assertRaises(FileExistsError):
            m.main([str(first), "--out", str(self.out)])

    def test_failures_before_write(self):
        for i, bad in enumerate(("net", "m9.hop_1", "reference_residual", "residual_stall", "s7_rows",
                                 "budget", "residual_new", "ipc", "missing_ref")):
            with self.subTest(bad=bad):
                rows = fixture()
                mech, hist = diagnostics(rows[-1])
                if bad == "missing_ref":
                    del rows[2]
                else:
                    owner = mech if bad == "residual_stall" else hist if bad == "s7_rows" else rows[-1]
                    owner[bad] += 1
                path = self.folder(str(i), rows, (mech, hist))
                with self.assertRaises(ValueError):
                    m.main([str(path), "--out", str(self.out)])
                self.assertFalse(self.out.exists())

    def test_only_matched_fast_has_no_dangling_links(self):
        row = fixture()[2]
        row["ipc_ratio_vs_nopf"] = 1.1
        folder = self.folder("single", [row])
        m.main([str(folder), "--out", str(self.out)])
        self.assertEqual(self.read("per_window")[0]["ipc_ratio_vs_nopf"], "")
        report = (self.out / "README.md").read_text()
        for name in ("controls", "axes", "lifecycle", "mechanisms"):
            self.assertNotIn(f"({name}.csv)", report)

    def test_duplicates_and_zero(self):
        a = self.folder("a", fixture())
        b = self.folder("b", fixture(cycles=500))
        with self.assertRaisesRegex(ValueError, "conflicting observations"):
            m.main([str(a), str(b), "--out", str(self.out)])
        zero = fixture(b=0)
        for r in zero:
            for k in m.COUNTS:
                r[k] = 0
        m.main([str(self.folder("zero", zero)), "--out", str(self.out)])
        self.assertTrue(all(r["net_share_mean"] == "" for r in self.read("grouped")))
        for row in self.read("per_window"):
            if row["arm"] == "fast":
                self.assertEqual(row["same_budget"], "True")
            if row["arm"] == m.arm_name("fast", b=0):
                self.assertEqual(row["xlat_miss_share"], "")
                self.assertEqual(float(row["issued_btu_per_ki"]), 0)
        self.assertFalse((self.out / "diagnostics.csv").exists())


if __name__ == "__main__":
    unittest.main()
