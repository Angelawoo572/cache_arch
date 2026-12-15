"""Deadline boundaries, utility semantics, locked release and fit provenance."""

import subprocess
import unittest
from collections import Counter

import numpy as np
from address_data import EARLY, SEEDS
from lead_a_conv import cost, expand, taps
from lead_a_data import OUT, WORK, read
from lead_a_fit import targets
from stream_a_diagnostics import unpack
from stream_a_fit import Arch


class TestLead(unittest.TestCase):
    def test_filter_expansion(self):
        rng = np.random.default_rng(1)
        for context in ("base", "full"):
            a = Arch(3, 0, 0, 0, context)
            x = rng.normal(size=(20, len(a.idx(False)))).astype("f")
            for width in (1, 3, 5):
                p = rng.normal(size=width + x.shape[1] - a.b + 1).astype("f")
                conv = (taps(x, a.b, width) @ p[:width]).reshape(len(x), a.b)
                idle = x[:, a.b :] @ p[width:-1] + p[-1]
                w, b = expand(a, width, p)
                np.testing.assert_allclose(np.column_stack((conv, idle)), x @ w + b, atol=1e-6)
                self.assertLessEqual(np.count_nonzero(w), cost(a, width)["read_mac"])

    def test_completion(self):
        WORK.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-Werror",
                "-Wall",
                "-Wextra",
                "-fsanitize=undefined",
                "-fsanitize-undefined-trap-on-error",
                "analysis/test_lead_a.cc",
                "-o",
                WORK / "test",
            ],
            check=True,
        )
        subprocess.run([WORK / "test"], check=True)

    def test_training_mass(self):
        labels = np.array([[[1, 1, 1, 0], [2, 2, 0, 2]], [[1, 0, 0, 0], [0, 0, 0, 0]]], "f")
        np.testing.assert_array_equal(targets(labels, None, "timely"), [[1, 2, 1], [0, 0, 1]])
        np.testing.assert_array_equal(targets(labels, None, "onset"), [[2, 2, 1], [0, 0, 1]])
        np.testing.assert_array_equal(targets(labels, None, "slack"), [[0.5, 2, 1], [0, 0, 1]])
        np.testing.assert_array_equal(targets(labels, None, "whole"), [[1, 2, 1.5], [1, 0, 1.5]])

    @unittest.skipUnless((OUT / "later.csv").exists(), "needs the full release")
    def test_images(self):
        for name in ("selected", "omit", "scalar", "scalar_omit", "shuffle", "linear", "shared"):
            folds = {w.split("_")[1] for w in EARLY} if name.endswith("omit") else {"none"}
            rows = read(name)
            self.assertCountEqual(
                [(int(r["seed"]), r["omitted"]) for r in rows],
                [(s, h) for s in SEEDS for h in folds],
            )
            for r in rows:
                a, _ = unpack(r)
                for key in (
                    "latency",
                    "ii",
                    "model_bytes",
                    "queue_bytes",
                    "history_bytes",
                    "state_bytes",
                ):
                    self.assertEqual(a.cost()[key], int(r[key]))
        winner = next(r for r in read("choice") if int(r["selected"]))
        best = max(
            (r for r in read("choice") if int(r["feasible"])),
            key=lambda r: (float(r["net"]), float(r["ticks"]), -float(r["proposals"])),
        )
        self.assertEqual(best, winner)
        r = read("selected")[0]
        a, _ = unpack(r)
        self.assertEqual(
            winner["variant"], f"{r['target']}_{a.key}_{r['lr']}_{r['epoch']}@{r['method']}"
        )
        self.assertTrue(
            all(
                n in (1, len(SEEDS))
                for n in Counter((r["model"], r["window"]) for r in read("later")).values()
            )
        )


if __name__ == "__main__":
    unittest.main()
