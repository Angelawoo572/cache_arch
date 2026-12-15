"""Check residual eligibility, exact candidate addresses and the integer readout."""

import unittest

import numpy as np
from list_residual import eligible, masks
from local_data import BINS, candidates
from local_design import SLOPE, K, evaluate, scores
from local_transfer import fixed_count


class Local(unittest.TestCase):
    def test_joint_reference(self):
        f, b = np.meshgrid(np.arange(4), np.arange(4))
        want = np.zeros((4, 4), dtype=bool)
        want[1:3, 1:3] = True
        np.testing.assert_array_equal(eligible(f, b), want)
        m = masks(f, b, np.zeros_like(f))
        self.assertEqual(m["recovered"].sum(), 4)
        self.assertEqual(m["lost_linked"].sum(), 0)

    def test_recent_excludes_current(self):
        lines = np.full(6, 400, dtype="i8")
        ids = np.arange(6)
        choices = candidates(lines, ids, np.array([1, 2, 3, 4, 5, 0]))
        self.assertEqual(choices[0, 0], 1)
        self.assertEqual(choices[1, 0], 2)
        self.assertEqual(choices[4, 0], 33)
        self.assertEqual(choices[5, 0], 1)
        self.assertEqual(choices[5, 1], 6)
        self.assertTrue((candidates(lines, ids, np.zeros(6))[:, 0] == 1).all())

    def test_blocked_bin_uses_rank_but_no_packet(self):
        x = np.zeros((1, BINS + 4), dtype="i4")
        valid = np.ones((1, BINS), bool)
        valid[0, 0] = False
        w = np.zeros(K + 3, "i4")
        result = (x, None, np.array([[0, 1, 12, 1], [0, 1, 13, 0]]), np.array([[0, 1]]), valid)
        first = evaluate(result, "shared", w, 1, 0)
        both = evaluate(result, "shared", w, 2, 0)
        self.assertEqual((first["proposals"], first["targets"]), (0, 0))
        self.assertEqual((both["proposals"], both["targets"]), (1, 2))
        self.assertEqual(both["original_miss_targets"], 1)
        self.assertEqual(fixed_count(result, "shared", w, 1, 2), 2)
        self.assertEqual(fixed_count(result, "shared", w, 0, 2), 0)
        self.assertEqual(both["match_only_outside_target"], 0)

    def test_context_can_change_rank(self):
        x = np.zeros((2, BINS + 4), dtype="i4")
        x[1, BINS + 2] = 127
        common = np.ones(K + 3, dtype="i4")
        base = scores(x, "shared", common)
        self.assertTrue(np.all(np.diff(base, axis=0) == 127 * BINS))
        model = np.r_[common, np.array([2, -1], "i4")]
        self.assertEqual(len(model), K + 3 + len(SLOPE["service"]))
        first, last = np.argmax(scores(x, "service", model), axis=1)
        self.assertEqual((first, last), (0, BINS - 1))
