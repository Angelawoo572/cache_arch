"""The B gate owns each root and child, including after coalescing."""

import csv
import unittest

from path_summary import OUT, aggregate, read


class Admission(unittest.TestCase):
    def test_accounting(self):
        for table in ("screen", "thresholds", "design", "test", "spatial"):
            for row in read(table):
                r = {k: int(v) for k, v in list(row.items())[4:]}
                self.assertEqual(r["gained"] - r["lost"], r["net"])
                self.assertEqual(r["hit"] - r["baseline"], r["net"])
                if row["variant"] in (
                    "bypass",
                    "prior",
                    "previous_query",
                    "old",
                    "unfiltered",
                    "uncharged",
                ):
                    continue
                self.assertEqual(r["evaluated"] + r["admission_overflow"], r["b_calls"])
                self.assertEqual(r["allowed"] + r["rejected"], r["evaluated"])
                for sent, tickets in [("roots", "root_tickets"), ("children", "child_tickets")]:
                    self.assertLessEqual(r[sent], r[tickets])
                    self.assertLessEqual(r[tickets], r["allowed"])

    def test_counterfactuals(self):
        runs = read("test")
        for k in ("selected", "deny", "charged", "delta"):
            group = [r for r in runs if r["variant"] == k]
            self.assertEqual(len({(r["window"], r["seed"]) for r in group}), 40)
            self.assertGreater(sum(int(r["evaluated"]) for r in group), 0)
            if k == "deny":
                self.assertFalse(
                    any(
                        int(r[key])
                        for r in group
                        for key in (
                            "allowed",
                            "roots",
                            "children",
                            "child_calls",
                            "root_proposals",
                            "child_proposals",
                        )
                    )
                )
            elif k == "charged":
                self.assertFalse(any(int(r["rejected"]) for r in group))
            else:
                for key in ("roots", "children", "rejected"):
                    self.assertGreater(sum(int(r[key]) for r in group), 0)

    def test_earlier_replay(self):
        with (OUT.parent / "plan/later.csv").open() as f:
            old = aggregate(csv.DictReader(f))
        data = aggregate(read("test"))
        self.assertEqual(data["prior"], old["joint"])
        self.assertEqual(data["previous_query"], old["B_query"])
        self.assertEqual(data["selected"], data["local_scalar"])


if __name__ == "__main__":
    unittest.main()
