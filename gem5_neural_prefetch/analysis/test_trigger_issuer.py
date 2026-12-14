"""Boundary and credit conservation tests for the M11 Fast reservation."""

import unittest

import numpy as np
from trigger_issuer import usage


def row(tick, unit=1, stage=4, reason=0):
    return [tick, unit | (stage << 8) | (reason << 16), 0, 0, 0, 0]


class IssuerTests(unittest.TestCase):
    def test_absolute_epoch_and_squash(self):
        # Two ticks per cycle. Epoch 1 ends at tick 63, not 32 ticks after ROI start.
        a = np.array([row(39, 1, 9, 1), row(50), row(61, 1, 2, 2)], dtype=np.uint64)
        b = np.array([row(63, 2), row(64), row(64, 2, 10, 1), row(90, 2, 2, 9)], dtype=np.uint64)
        records, counts = usage([a, b], period=2, budget=2, start=39, end=129)
        np.testing.assert_array_equal(records, [[1, 2], [2, 1]])
        self.assertEqual(records.dtype, np.dtype("<u8"))
        self.assertEqual(counts["issued_stride"], 2)
        self.assertEqual(counts["issued_spp"], 1)
        self.assertEqual(counts["post_issue_squashes"], 1)
        self.assertEqual(counts["conventional_redundant"], 1)
        self.assertEqual(counts["interior_epochs"], 2)
        self.assertEqual(counts["interior_free"], 3)
        self.assertEqual(counts["interior_empty"], 1)

    def test_reject_cross_block_overrun(self):
        a = np.array([row(48), row(54, 2)], dtype=np.uint64)
        b = np.array([row(55)], dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, "shared cap"):
            usage([a, b], period=1, budget=2, start=0, end=64)

    def test_no_issue_stage(self):
        a = np.array([row(32, 2, 9, 3), row(33, 1, 2, 1)], dtype=np.uint64)
        records, counts = usage([a], period=1, budget=2, start=32, end=63)
        self.assertEqual(records.shape, (0, 2))
        self.assertEqual(counts["interior_free"], 0)


if __name__ == "__main__":
    unittest.main()
