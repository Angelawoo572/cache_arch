"""Check the deployed C++ state and all 30 policy images without log files."""

import subprocess
import unittest

import numpy as np
from address_data import ROOT, SEEDS
from brain_c_data import DATA, OUT, ROW
from brain_c_eval import load
from brain_c_fit import build, credit, export, scores
from brain_c_train import PROGS


class TestRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        DATA.mkdir(parents=True, exist_ok=True)
        build()

    def test_state(self):
        binary = DATA / "test_brain_c"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "analysis/test_brain_c.cc",
                "-o",
                binary,
            ],
            cwd=ROOT,
            check=True,
        )
        subprocess.run([binary, OUT / "models/full_811.txt"], check=True)

    def test_integer_images(self):
        rng = np.random.default_rng(SEEDS[0])
        rows = np.zeros(8192, ROW)
        rows["x"] = rng.integers(0, 33, size=(len(rows), 32), dtype=np.int8)
        rows["x"][:, 0] = 32 * (rows["x"][:, 0] > 16)
        rows["x"][:31] = 0
        rows["x"][31:62] = 32
        for fold in ["full", *PROGS]:
            for seed in SEEDS:
                features, q, ttl, cut, _, _ = load(fold, seed)
                z = scores(rows, features, q)
                tmp = DATA / "roundtrip.txt"
                export(tmp, features, q, ttl, cut, rows, z)
                prefix = "full" if fold == "full" else "omit_" + fold
                source = OUT / "models" / f"{prefix}_{seed}.txt"
                self.assertEqual(tmp.read_bytes(), source.read_bytes())

    def test_duplicate_credit(self):
        ids = np.array([0, 4, 7, 4, 4, 0, 7], dtype=np.uint32)
        w = credit(ids)
        np.testing.assert_allclose(w, [0, 1 / 3, 1 / 2, 1 / 3, 1 / 3, 0, 1 / 2])


if __name__ == "__main__":
    unittest.main()
