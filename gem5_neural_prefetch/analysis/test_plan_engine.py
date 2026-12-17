"""Regression invariants across replay, counterfactuals, PC summaries and splits."""

import json
import subprocess
import unittest

from plan_io import EARLY, LATER, RAW, SEEDS, compile_source, read
from plan_select import candidates, selection


class PlanStudy(unittest.TestCase):
    def test_cycle_and_label_boundaries(self):
        compile_source(
            "test_plan_engine",
            "-fsanitize=undefined",
            "-fsanitize-undefined-trap-on-error",
            "-D_GLIBCXX_ASSERTIONS",
        )
        subprocess.run([RAW / "test_plan_engine"], check=True)

    def test_selection(self):
        options = candidates()
        contrasts = {r["variant"]: json.loads(r["config"]) for r in read("contrasts")}
        selected = selection()
        self.assertEqual(set(selected), {"joint", "reference", "routed", "autonomous", "full"})
        for name, row in selected.items():
            self.assertEqual(row["options"], options[row["key"]])
            if name != "reference":
                self.assertEqual(row["options"], contrasts[name])
        dev = read("dev")
        self.assertEqual({r["window"] for r in dev}, set(EARLY))
        self.assertTrue(set(EARLY).isdisjoint(LATER))
        self.assertEqual(len(dev), len(EARLY) * len(SEEDS) * len(options))
        self.assertTrue(all(int(r["different"]) == 0 for r in read("parity")))

    def test_pairing(self):
        primary = {(r["window"], r["seed"], r["variant"]): r for r in read("later")}
        for r in read("paired"):
            if r["variant"] != "minimum":
                self.assertEqual(primary[r["window"], r["seed"], r["variant"]], r)
        for r in primary.values():
            self.assertEqual(int(r["net"]), int(r["gained"]) - int(r["lost"]))
            self.assertEqual(int(r["net"]), int(r["hit"]) - int(r["baseline"]))
            self.assertEqual(
                int(r["gained"]),
                sum(int(r[k]) for k in ("from_a", "from_b", "both", "fragment_mix", "from_pf")),
            )
            self.assertLessEqual(int(r["q_peak"]), 8)
            self.assertLessEqual(int(r["peak_returns"]), 8)
            self.assertLessEqual(int(r["mac_peak"]), 8)
        loads = read("load_pairs")
        for w in LATER:
            for s in SEEDS:
                group = [r for r in loads if r["window"] == w and int(r["seed"]) == s]
                self.assertTrue(group)
                for k in ("joint", "A_only", "B_only", "pf"):
                    self.assertEqual(
                        sum(int(t[k]) for t in group), int(primary[w, str(s), k]["hit"])
                    )
                x = primary[w, str(s), "joint"]
                self.assertEqual(sum(int(t["gaps"]) for t in group), int(x["gaps"]))
                self.assertEqual(
                    sum(int(t["gained"]) - int(t["lost"]) for t in group), int(x["net"])
                )
