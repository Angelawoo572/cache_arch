"""Compare every transition with the original M9 scorer, including split cohorts."""

import unittest

import numpy as np
from brain_coverage import DATA, EVENT, join, paired, summary
from traversal_score import changes


class Coverage(unittest.TestCase):
    def setUp(self):
        code = np.arange(101, dtype="u1")
        self.ref = np.zeros((len(code), 10), dtype="<u8")
        self.ref[:, 0] = 0x400000 + 4 * (code.astype("u8") % 3)
        self.ref[:, 1] = code * 2
        self.ref[:, 9] = ((code >> 4) & 1) * 32
        self.pcs = np.unique(self.ref[:, 0])
        self.before = (code >> 2) & 3
        self.prior = self.before | self.ref[:, 9].astype("u1")
        self.event = np.zeros(len(code), dtype=EVENT)
        self.event["pc"] = self.ref[:, 0]
        self.event["va"] = self.ref[:, 1]
        self.event["outcome"] = code & 3

    def test_parity(self):
        mat = join(self.ref, self.prior, self.event, self.pcs)
        for part in range(len(self.pcs) + 1):
            if part < len(self.pcs):
                use = self.ref[:, 0] == self.pcs[part]
                result = summary(mat[part])
            else:
                use = np.ones(len(self.ref), bool)
                result = summary(mat.sum(axis=0))
            for cohort, prefix in [(self.ref[:, 9] != 0, ""), (np.ones(len(use), bool), "all_")]:
                check = changes(use & cohort, self.before, self.event["outcome"])
                for key in (
                    "timely",
                    "late",
                    "miss",
                    "other",
                    "gained",
                    "lost",
                    "net",
                    "reference_residual",
                    "residual_new",
                    "residual_now",
                    "residual_persistent",
                    "gained_from_residual",
                    "gained_from_other",
                ):
                    self.assertEqual(result[prefix + key], check[key])

    def test_live_reference(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        DATA.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=DATA) as tmp:
            runs = []
            for label in ["joint", "fast"]:
                folder = Path(tmp) / label
                (folder / "m5out").mkdir(parents=True)
                self.event.tofile(folder / "m5out/outcomes.bin")
                runs.append(dict(window="synthetic", seed="811", arm=label, run=str(folder)))
            base = changes(self.ref[:, 9] != 0, self.before, self.before)
            audit, current = paired("synthetic", runs, self.ref, self.prior, 10, base)
            self.assertEqual(audit[0]["all_changed"], (self.before != self.event["outcome"]).sum())
            self.assertGreater(audit[0]["all_changed"], 0)
            self.assertEqual(current[0]["all_changed"], 0)
            self.assertEqual(current[0]["net"], 0)
            self.assertEqual(current[0]["reference"], "live_fast")
            self.assertEqual(sum(a["all_loads"] for a in current[2]), len(self.event))
            with self.assertRaises(ValueError):
                list(paired("synthetic", [runs[0]], self.ref, self.prior, 10, base))

    def test_reject(self):
        for key in ("pc", "va", "outcome"):
            bad = self.event.copy()
            bad[key][9] = 9
            with self.assertRaises(ValueError):
                join(self.ref, self.prior, bad, self.pcs)
        with self.assertRaises(ValueError):
            join(self.ref, self.prior, self.event[:-1], self.pcs)
        with self.assertRaises(ValueError):
            join(self.ref, self.prior ^ 32, self.event, self.pcs)


if __name__ == "__main__":
    unittest.main()
