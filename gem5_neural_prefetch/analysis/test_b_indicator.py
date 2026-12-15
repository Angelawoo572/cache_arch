"""Synthetic same-cycle, delayed update and quantized score parity tests."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from b_indicator_run import BUNDLE, PARAMS, ROOT


class TestFrozenProducer(unittest.TestCase):
    def test_frozen_runtime(self):
        state = PARAMS["state"]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            program = Path(tmp) / "test_b_indicator"
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "analysis/test_b_indicator.cc",
                    "-o",
                    program,
                ],
                check=True,
            )
            subprocess.run(
                [
                    program,
                    BUNDLE / "weights.txt",
                    tmp,
                    str(state["shift"]),
                    str(state["delay"]),
                ],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
