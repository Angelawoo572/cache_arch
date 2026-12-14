import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import traversal_matrix as m

from traversal_tradeoffs import ANCHOR, arm, comparison, contrasts, design, index, tuning


def fake(windows):
    for win in windows:
        for b, arms in m.groups("sweep"):
            for a in [*arms, *win.conventional]:
                d = design(a)[1]
                yield dict(arm=a, reference_budget=b, reference=arms[0],
                           workload=win.name, offset=win.offset, window=win.key,
                           instructions=win.measure, original_misses=1000,
                           ipc=d or 1, dram_bytes=64000, dram_read_bursts=900,
                           timely_share=0.3, late_share=0.1, residual_stall_share=0.2,
                           timely=300, l2_mshr_blocked_cycles_per_ki=3,
                           controller_avg_read_queue=5, dtb_rdMisses_per_ki=12)


class Tradeoffs(unittest.TestCase):
    def setUp(self):
        self.windows = [w for w in m.windows("sweep") if not w.micro]
        self.data = index(fake(self.windows))

    def test_conditions(self):
        samples = list(contrasts(self.data))
        main = [r for r in samples if r.get("condition") is None
                and r["comparison"] == "corners_distance"]
        self.assertEqual(len(main), 1)
        self.assertEqual(main[0]["pairs"], 8 * len(self.windows))
        self.assertAlmostEqual(main[0]["ipc_ratio"], 8)
        for r in samples:
            if r["comparison"] == "same_distance_one_link":
                self.assertAlmostEqual(r["ipc_ratio"], 1)
            if r.get("condition"):
                self.assertEqual(r["pairs"], 4 * len(self.windows))

    def test_mismatch(self):
        a, b = [v[ANCHOR] for v in self.data.values()][:2]
        with self.assertRaises(ValueError):
            comparison([(a, b)])

    def test_cross_kernel(self):
        self.assertEqual(len(next(iter(self.data.values()))), 61)
        first = self.windows[0].name.split("_")[1]
        for w in self.windows:
            if w.name.split("_")[1] == first:
                self.data[w.key][ANCHOR]["ipc"] = 1000
        rows = list(tuning(self.data))
        self.assertEqual(sum(r["selector"] == "first_window" for r in rows), 8)
        for r in rows:
            if r["selector"] == "exclude_kernel" and r["window"].split("_")[1] == first:
                self.assertEqual(design(r["arm"])[1], 128)


if __name__ == "__main__":
    unittest.main()
