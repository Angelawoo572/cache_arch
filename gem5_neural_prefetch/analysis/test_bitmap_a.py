"""Verify the exact ranked output of each quantized image, including ties."""

import subprocess
import unittest
from pathlib import Path

import numpy as np
from address_data import EARLY, LATER, SEEDS
from bitmap_a_data import WORK, build, read
from bitmap_a_fit import predict


class TestBitmap(unittest.TestCase):
    def test_selection(self):
        self.assertEqual({row["window"] for row in read("dev")}, set(EARLY))
        self.assertEqual({row["window"] for row in read("later")}, set(LATER))
        options = [r for r in read("calibration") if r["scope"] == "all" and int(r["feasible"])]
        best = max(
            options, key=lambda r: (float(r["net"]), float(r["net_ticks"]), -float(r["proposals"]))
        )
        locked = read("selected")
        self.assertEqual({r["tag"] for r in locked}, {best["tag"]})
        self.assertEqual({int(r["seed"]) for r in locked}, set(SEEDS))
        for r in locked:
            (twin,) = [
                x for x in read("degrees") if x["seed"] == r["seed"] and x["degree"] == r["degree"]
            ]
            self.assertEqual(Path(r["model"]).read_bytes(), Path(twin["model"]).read_bytes())

    def test_controls(self):
        for name in ("later", "rule_windows", "sensitivity_windows"):
            for row in read(name):
                self.assertEqual(int(row["gained"]) - int(row["lost"]), int(row["net"]))
                self.assertEqual(int(row["hit"]) - int(row["baseline"]), int(row["net"]))
                self.assertLessEqual(int(row["extra_matches"]), int(row["extra"]))
                self.assertLessEqual(int(row["issued"]), int(row["proposals"]))
                if row["tag"] == "omit":
                    self.assertEqual(row["window"].split("_")[1], row["omitted"])
                if row["tag"] in ("clamp", "counts", "paced", "degree1"):
                    self.assertEqual(int(row["extra"]), 0)

    def test_integer_replay(self):
        build("test_bitmap_a", "check")
        expected = []
        data = []
        for row in read("degrees") + read("omit"):
            bins = int(row["bins"])
            rng = np.random.default_rng(int(row["seed"]))
            x = rng.integers(0, 128, (512, bins + 3), dtype="i4")
            x[:, -2] = rng.integers(-127, 128, len(x))
            x[:3] = np.array([0, 1, 127])[:, None]
            taps = np.fromstring(row["taps"], sep=" ", dtype="i4")
            ctx = np.fromstring(row["context"], sep=" ", dtype="i4")
            scores = predict(x.astype("f"), bins, taps, ctx)
            degree = int(row["degree"])
            idx = np.argsort(-scores, axis=1, kind="stable")[:, :degree]
            mask = np.take_along_axis(scores, idx, axis=1) >= int(row["cutoff"])
            expected.append(np.pad((1 + idx * int(row["width"])) * mask, ((0, 0), (0, 4 - degree))))
            data.append(f"{row['model']} {len(x)}\n")
            data.append(" ".join(map(str, x.ravel())) + "\n")
        out = subprocess.run(
            [WORK / "check"], input="".join(data), text=True, capture_output=True, check=True
        )
        actual = np.fromstring(out.stdout, sep=" ", dtype="i4").reshape(-1, 4)
        np.testing.assert_array_equal(actual, np.concatenate(expected))


if __name__ == "__main__":
    unittest.main()
