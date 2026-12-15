"""Execute authorized and denied plans under the real callback scheduler."""

import subprocess
import tempfile
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]


class CommitPath(unittest.TestCase):
    def test_runtime(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "raw") as tmp:
            d = Path(tmp)
            (d / "keys").write_text("typed1 1 1 0 2 8 8 8\n" + "0 " * 17)
            (d / "list_keys").write_text("typed1 2 1 0 2 8 8 8\n" + "0 " * 17)
            for label, cut in [("no", 1), ("yes", 0)]:
                (d / label).write_text(f"joint1 off keys c_{label} neural fixed 0 2 0 0 0 4\n")
                (d / ("list_" + label)).write_text(
                    f"joint1 off list_keys c_{label} neural fixed 0 2 0 0 0 4 list1 2 2 0 0\n"
                )
                (d / ("c_" + label)).write_text(
                    f"brain1 1 1 1 128 3 2\n7 2 5 35 1 {cut} 0\n0\n" + "0 0\n" * 7
                )
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O2",
                    "-fsanitize=undefined",
                    "-fsanitize-undefined-trap-on-error",
                    str(Path(__file__).with_suffix(".cc").resolve()),
                    "-o",
                    "test",
                ],
                check=True,
                cwd=d,
            )
            subprocess.run(["./test"], cwd=d, check=True)


if __name__ == "__main__":
    unittest.main()
