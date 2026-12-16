"""Check scaled-field labels against a tiny trace with out-of-order issue."""

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
QUERY = struct.Struct("<16bIBBBBBhB")
TARGET = struct.Struct("<IiIi")
EMPTY = (0, -(1 << 31), 0, -(1 << 31))


class FieldLabels(unittest.TestCase):
    def test_labels(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "raw") as tmp:
            path = Path(tmp)
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    STUDY / "analysis/route_field_labels.cc",
                    "-o",
                    path / "label",
                ],
                check=True,
            )
            # (retire cycle, issue cycle, PC, VA, bytes, value, Fast service ticks)
            rows = [
                (10, 5, 1, 0x1004, 4, 0, 0),
                (13, 12, 2, 0x8040, 4, 0, 0),  # before the root
                (16, 11, 1, 0x100C, 2, 0, 0),  # wrong width
                (17, 12, 3, 0x100C, 4, 0, 0),  # wrong PC
                (18, 10, 1, 0x100C, 4, 0x100000010, 21),
                (19, 15, 2, 0x8044, 4, 0, 10),  # issued before root retirement
                (20, 19, 2, 0x8040, 4, 0, 20),
                (21, 20, 2, 0x8048, 4, 0, 21),  # same slack as 6
                (22, 16, 1, 0x100C, 4, 0x20, 0),  # later version of the same root
                (23, 22, 2, 0x8080, 4, 0, 10),
                (24, 13, 1, 0x1008, 4, 0x30, 31),
                (25, 10, 2, 0x80C0, 4, 0, 0),  # issued at trigger
                (27, 11, 2, 0x80C0, 4, 0, 41),
                (29, 21, 1, 0x1004, 4, 0, 0),  # horizon crosses split
                (45, 30, 1, 0x1060, 4, 0, 0),
                (49, 40, 1, 0x1058, 4, 0x10, 10),
                (54, 47, 2, 0x8040, 4, 0, 11),
                (59, 51, 1, 0x1060, 4, 0, 0),  # no targets
                (65, 54, 1, 0x1060, 4, 0, 0),  # incomplete horizon
                (81, 75, 2, 0x8040, 4, 0, 10),
            ]
            with (path / "x.clock").open("wb") as clock, (path / "load").open("wb") as load:
                for at, issue, pc, va, width, value, service in rows:
                    clock.write(struct.pack("<3I", at, issue, 0))
                    load.write(struct.pack("<10Q", pc, va, 0, value, width, 0, 0, service, 0, 0))
            (path / "fast").write_bytes(bytes(33 if r[2] == 2 else 0 for r in rows))
            (path / "shadow").write_bytes(bytes(0 if i in (6, 7) else 2 for i in range(len(rows))))
            x = tuple(range(-8, 8))
            with (path / "x.choices").open("wb") as out:
                for i, lane, shift in [
                    (0, 0, 2),
                    (0, 1, 0),
                    (0, 1, 2),
                    (13, 1, 2),
                    (14, 2, 2),
                    (17, 1, 2),
                    (18, 2, 2),
                ]:
                    root = rows[i][3] + 32 * (4 if i < 14 else -4)
                    out.write(
                        struct.pack("<3Q16bIi4x4B", 2, 0x8000, root, *x, i, shift, 4, lane, 2, 0)
                    )

            def labels(split):
                args = ["./label", "x", "load", "fast", "shadow", "10", str(split)]
                subprocess.run(args + ["20", "32", "2,1,3", "out"], cwd=path, check=True)
                blob = (path / "out").read_bytes()
                size = QUERY.size + 3 * TARGET.size
                return [
                    (
                        QUERY.unpack_from(blob, i),
                        list(TARGET.iter_unpack(blob[i + QUERY.size : i + size])),
                    )
                    for i in range(0, len(blob), size)
                ]

            a, b, c = labels(14)
            self.assertEqual(a[0], (*x, 0, 0, 1, 2, 4, 4, 4, 0))
            self.assertEqual(a[1], [(6, 4, 5, 1), (12, -8, 12, -8), EMPTY])
            self.assertEqual(b[0], (*x, 14, 1, 2, 2, 4, 32, -4, 0))
            self.assertEqual(b[1], [(16, -1, 16, -1), EMPTY, EMPTY])
            self.assertEqual(c[1], [EMPTY] * 3)
            self.assertEqual([r[16:18] for r, _ in labels(0)], [(0, 1), (13, 1), (14, 1), (17, 1)])
