"""Regressions for the distance model and the checked-in locked comparisons."""

import json
import unittest

import numpy as np
from distance_data import Bank, layouts
from distance_report import OUT, data
from distance_select import perf
from distance_train import architecture


class DistanceTests(unittest.TestCase):
    def test_overlap(self):
        m = Bank(4, 4, 2, 16, 4).matrix()
        self.assertEqual(m.shape, (64, 4))
        np.testing.assert_array_equal(m[2], [0.5, 0.5, 0, 0])
        np.testing.assert_array_equal(m[:10].sum(1), 1)
        self.assertFalse(m[10:].any())
        self.assertTrue(all(s.step * (s.bins - 1) + s.width <= 64 for s in layouts()))

    def test_resource_counts(self):
        s = Bank(4, 8, 8, 32, 16)
        a = architecture(s, 16)
        self.assertEqual(a["macs"], 7 * 16 + 16 * 5)
        self.assertEqual(a["weights_bits"], 2240)
        self.assertEqual(perf(s, 16), (11, 8))
        self.assertLess(perf(s, 16)[0], perf(s, 16, 8)[0])

    def test_score_and_inference_checks(self):
        rows = data("third_audit")
        self.assertTrue(all(int(r["mismatches"]) == 0 for r in rows))
        expected = sum(int(r["admitted_c"]) for r in rows if not r["window"].endswith("__o0"))
        self.assertEqual(sum(int(r["verified"]) for r in data("verification")), 5 * expected)
        p = json.loads((OUT / "policy.json").read_text())
        chosen = [r for r in data("mlp_choice") if r["selected"] == "1"]
        self.assertEqual([r["variant"] for r in chosen], [p["spec"]["key"] + "@" + p["method"]])
        self.assertEqual(chosen[0]["feasible"], "1")

    def test_rebooking(self):
        rows = {
            r["method"]: r for r in data("summary") if r["service"] == "-1" and r["scope"] == "all"
        }
        self.assertEqual(rows["fifo_0"]["net"], rows["deadline_0"]["net"])
        self.assertEqual(rows["fifo_6"]["net"], rows["serial_32"]["net"])
        self.assertEqual(rows["fifo_0"]["net"], rows["parallel_32"]["net"])
        self.assertEqual(rows["rule"]["net"], rows["depth_32"]["net"])
        self.assertEqual(rows["none"]["proposals"], "0")
        self.assertEqual(rows["fifo_0"]["pf_loss"], "0")
        self.assertGreater(int(rows["fifo_6"]["pf_loss"]), 0)
        self.assertEqual(rows["fifo_0"]["net"], str(sum(int(r["net"]) for r in data("oracle_pc"))))
        self.assertEqual(rows["mlp"]["fits"], "5")
        for r in rows.values():
            self.assertAlmostEqual(float(r["net"]), float(r["gained"]) - float(r["lost"]))
            self.assertAlmostEqual(float(r["hit"]), float(r["baseline"]) + float(r["net"]))


if __name__ == "__main__":
    unittest.main()
