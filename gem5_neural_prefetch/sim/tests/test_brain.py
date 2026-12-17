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
            for label in ("yes", "no"):
                (d / ("early_" + label)).write_text(
                    (d / label).read_text().strip()
                    + " list1 1 1 0 0 route1 0 0 0 0 off 0 off 0 off 0 return1\n"
                )
            # Equal query/key scores select lead 16. The synthetic network
            # has a long pipeline so another commit can arrive in flight.
            (d / "positions").write_text(
                "positions1 2 8 16 8 66 3 30\nfield1 one 1 1 1 " + "0 " * 46
            )
            (d / "position").write_text(
                (d / "yes").read_text().strip()
                + " list1 1 1 0 0 route1 0 0 1 0 off 0 off 0 off 0 position1 positions 1\n"
            )
            (d / "position_return").write_text(
                (d / "position").read_text().strip() + " return1\n"
            )
            for entries in (0, 8, 16, 32, 33):
                (d / f"fifo_{entries}").write_text(
                    (d / "position_return").read_text().strip() + f" packets1 {entries}\n"
                )
            for order in range(5):
                (d / f"schedule_{order}").write_text(
                    (d / "list_yes").read_text().strip()
                    + f" route1 1 0 1 0 off 0 off 0 off 0 return1 schedule1 64 {order} 0\n"
                )
            (d / "pressure").write_text(
                (d / "list_no").read_text().strip()
                + " route1 1 0 1 0 off 0 off 0 off 0 return1 schedule1 8 0 2\n"
            )
            (d / "pressure_head").write_text(
                "route1 8 1 1 2 5 2\n0 1 2 3 4 5 6 7\n0 2 0 0 0 0 0 0 0\n0 1\n"
            )
            (d / "relax").write_text(
                (d / "list_no").read_text().strip()
                + " route1 1 0 1 0 off 0 off 0 off 0 return1 schedule1 8 0 0 pressure1 1 pressure_head\n"
            )
            for pre in range(3):
                (d / f"pre_{pre}").write_text(
                    (d / "schedule_2").read_text().strip().replace(" 0 4 list1", " 0 1 list1")
                    + f" stream1 {pre} 1 1\n"
                )
            (d / "mask").write_text("route1 1 1 1 2 5 7\n6\n0 1\n0 1\n")
            (d / "child").write_text(
                (d / "list_yes").read_text().strip() + " route1 1 0 1 2 off 0 mask 7 off 0\n"
            )
            (d / "a").write_text("A1 8 4 4 16 4 32 1024 1 1 11 3 6 0\n1\n0 0 0\n")
            (d / "local").write_text(
                "joint1 a off c_yes neural fixed 0 2 0 0 0 4 list1 2 2 0 0 route1 1 1 0 0 mask 0 off 0 off 0\n"
            )
            (d / "mass").write_text("route1 1 1 1 2 5 1\n11\n0 2\n0 1\n")
            for mode in (2, 3, 4):
                (d / f"watch{mode}").write_text(
                    f"joint1 a off c_yes neural fixed 0 2 0 0 {mode} 4 list1 2 2 0 0 route1 1 1 0 0 mass 1 off 0 off 0\n"
                )
            (d / "average").write_text("att1 mean 1 2 51 16 22\n1 0 0 0 0 0 0 0\n1\n")
            (d / "temporal").write_text(
                (d / "local").read_text().strip() + " temporal1 average 1 0 self\n"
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
