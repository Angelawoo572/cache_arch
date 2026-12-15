"""Exact-count checks on synthetic one-slot graphs, including split loads."""

import unittest
from itertools import product

import numpy as np
from offset_oracle import greedy_slot, one_slot


def brute_force(left, frags, need):
    options = [[None, *frags[left == i]] for i in np.unique(left)]
    best = 0
    for assignment in product(*options):
        actual = np.zeros_like(need)
        for j in assignment:
            if j is not None:
                actual[j // 2] |= 1 << (j & 1)
        best = max(best, np.count_nonzero((need != 0) & ((actual & need) == need)))
    return best


class OracleTests(unittest.TestCase):
    def assert_optimal(self, left, frags, need):
        a = np.array(left, dtype="i")
        f = np.array(frags, dtype="u4")
        n = np.array(need, dtype="u1")
        hit = one_slot(a, f, n)
        self.assertEqual(len(np.unique(a[hit])), hit.sum())
        mask = np.zeros_like(n)
        np.bitwise_or.at(mask, f[hit] // 2, 1 << (f[hit] & 1))
        self.assertTrue(np.all((mask == 0) | (mask == n)))
        self.assertEqual(np.count_nonzero(mask), brute_force(a, f, n))

    def test_greedy_can_block_an_exact_solution(self):
        a = np.array([0, 0, 1])
        f = np.array([0, 2, 0])
        n = np.array([1, 1], "u1")
        early = np.array([1, 2, 1])
        self.assertEqual(greedy_slot(a, f, early, n).sum(), 1)
        self.assertEqual(one_slot(a, f, n).sum(), 2)

    def test_assignment_reorders_slots(self):
        self.assert_optimal([4, 4, 9], [0, 2, 0], [1, 1])

    def test_split_needs_two_different_slots(self):
        self.assert_optimal([0, 0], [0, 1], [3])
        self.assert_optimal([0, 1], [0, 1], [3])

    def test_preserve_already_covered_and_single_fragments(self):
        self.assert_optimal([0, 0, 1, 2, 3], [0, 2, 3, 4, 5], [0, 2, 1])
        self.assert_optimal([], [], [0, 1, 2, 3])

    def test_fragment_maximization_can_drop_a_demand(self):
        self.assert_optimal([0, 0, 1, 1], [0, 2, 1, 4], [3, 1, 1])

    def test_small_random_graphs(self):
        rng = np.random.default_rng(719)
        for _ in range(32):
            need = rng.integers(0, 4, size=5)
            event, frag = np.where(rng.uniform(size=(4, 10)) < 0.28)
            self.assert_optimal(event, frag, need)
