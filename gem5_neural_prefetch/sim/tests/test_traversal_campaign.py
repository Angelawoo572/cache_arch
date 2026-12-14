"""Campaign coverage, validation order and export guards."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import traversal_campaign as campaign
import traversal_matrix as matrix


class Campaign(unittest.TestCase):
    def test_matrix_exact(self):
        groups = list(campaign.batches())
        self.assertEqual(len(groups), 140)
        self.assertEqual(len({x[0] for x in groups}), len(groups))
        jobs = [j for _, _, group in groups for j in group]
        want = set(matrix.jobs("sweep", list(matrix.windows("sweep"))))
        self.assertEqual(set(jobs), want)
        self.assertEqual(len(want), 1152)
        for tag, w, group in groups:
            self.assertTrue(tag.startswith(w.key + "__"))
            self.assertTrue(group[0].name.startswith("m9_fast_"))
            self.assertTrue(group[0].capture)
            self.assertTrue(all(j.win == w for j in group))
            self.assertTrue(all(j.name[-2:] == tag[-2:] for j in group))
            if "__pair_" in tag:
                self.assertEqual([j.name for j in group if j.capture],
                                 [matrix.arm("fast"), matrix.arm("all")])
        duplicates = {j for j in jobs if jobs.count(j) > 1}
        self.assertEqual({j.name for j in duplicates}, {matrix.arm("fast")})

    def test_export_refuses_incomplete_empty_set(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            campaign.collect([], None, False)


if __name__ == "__main__":
    unittest.main()
