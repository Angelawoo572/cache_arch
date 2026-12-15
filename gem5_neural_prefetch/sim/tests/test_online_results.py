"""Validate matched controls and reject leaks in a supposedly blocked arm."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online_results import CONTROLS, SEEDS, pairing, summary, validate


def row(a, ipc):
    return {
        "arm": a,
        "roi_insts": 1000000,
        "warmup": 250000,
        "ipc": ipc,
        "online_ticks": 250000000 / ipc,
        "cycles": 1000000 / ipc,
        "period": 250,
        "controller_avg_read_queue": 0,
        "controller_avg_write_queue": 0,
        "pressure_samples": 100,
        "max_jobs": 1,
        "max_queue": 0,
        "issued_btu": 0,
        "l2_demand_misses": 100,
        "l3_demand_misses": 20,
        "l2_mshr_blocked_cycles": 2,
        "stats_extra_insts": 2000,
        "dram_bytes_per_ki": 32,
        "dram_bytes": 32000,
    }


class Matched(unittest.TestCase):
    def test_forbidden_path(self):
        blocked = row("block_b", 1)
        validate(blocked)
        blocked.update(issued_btu=1, learned_children_sent=1)
        with self.assertRaises(AssertionError):
            validate(blocked)
        blocked.update(arm="neural")
        validate(blocked)

    def test_paired_geometric_means(self):
        index = {}
        for w, x in (("x", 4), ("y", 1)):
            for a in CONTROLS:
                index[a, 0, w] = row(a, 1)
            for s in SEEDS:
                index["neural", s, w] = row("neural", x)
                index["open_b", s, w] = row("open_b", 1)
        table, _ = summary(index, ["x", "y"])
        data = {r["arm"]: r for r in table}
        self.assertAlmostEqual(data["neural"]["ipc_vs_fast"], 100)
        self.assertEqual(data["fast"]["replicates"], 1)
        self.assertEqual(data["neural"]["replicates"], len(SEEDS))
        d = list(pairing(index, ["x", "y"]))
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0]["b"], "open_b")
        self.assertAlmostEqual(d[0]["ipc_pct"], 100)
        self.assertEqual(d[0]["sd"], 0)


if __name__ == "__main__":
    unittest.main()
