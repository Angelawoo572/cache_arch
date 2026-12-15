"""Parameter and coverage checks independent of the external simulator."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "sim"))
import brain_runs as br


class Selection(unittest.TestCase):
    def test_no_held_windows(self):
        settings = br.grid()
        cases = []
        for arm in settings:
            for w in br.windows():
                cases.append(
                    {
                        "arm": arm,
                        "window": w.split("__")[0] + "__o0",
                        "ipc": 0.8,
                        "dram_bytes_per_ki": 1000 if arm == "fixed1024" else 1100,
                    }
                )
        self.assertEqual(br.select(cases, settings)[0]["arm"], "fixed1024")
        cases[0]["window"] = br.windows()[0]
        with self.assertRaises(AssertionError):
            br.select(cases, settings)

    def test_lifetime_only(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "raw") as tmp:
            root = Path(tmp)
            for unit in "abc":
                (root / unit).mkdir()
                (root / unit / "models").symlink_to(
                    br.ROOT / unit / "models", target_is_directory=True
                )
            with patch.object(br, "ROOT", root):
                for arm, p in br.grid().items():
                    source = root / "c/models/full_811.txt"
                    folder = br.model(arm, 811, "gap_pr_urand20__o0", p, "screen")
                    tokens = (folder / (arm + ".txt")).read_text().split()
                    compiled = (STUDY / tokens[3]).read_text().split()
                    original = source.read_text().split()
                    original[4] = str(p["cycles"])
                    self.assertEqual(compiled, original)

    def test_grid_size_and_warm_ranking(self):
        self.assertEqual(len(br.grid()), 16)
        with (br.ROOT / "candidates.csv").open() as f:
            observed = list(csv.DictReader(f))
        self.assertEqual(len(observed), len(br.grid()))
        self.assertEqual(len(br.finalists()), 5)
        self.assertIn("fixed1024", br.qualification())
        self.assertIn("d2_1024", br.qualification())
        self.assertIn("d2_0", br.qualification())


if __name__ == "__main__":
    unittest.main()
