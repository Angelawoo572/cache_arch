import itertools
import random
import unittest

import numpy as np

from traversal_fields import Relation
from traversal_slots import capacity, match


class SlotLimits(unittest.TestCase):
    def test_reassign(self):
        self.assertEqual(match({1: [0, 1], 2: [0]}, 1), 2)
        self.assertEqual(match({1: [0], 2: [0], 3: [0]}, 2), 2)
        self.assertEqual(match({}, 1), 0)
        with self.assertRaises(ValueError):
            match({}, 0)

    def test_against_exhaustive(self):
        rng = random.Random(885)
        for i in range(60):
            edges = {j: [f for f in range(3) if rng.randrange(2)] for j in range(6)}
            for k in (1, 2, 3):
                best = max(sum(v is not None for v in ways)
                           for ways in itertools.product(*[[None, *e] for e in edges.values()])
                           if all(ways.count(f) <= k for f in range(3)))
                self.assertEqual(match(edges, k), best)

    def test_first_use_dedup_and_sources(self):
        # 3 distinct timely targets on two fills. Last field is 1 cycle short.
        fills = np.zeros((2, 11), dtype=np.uint64)
        fills[:, 0] = [10, 30]
        fills[0, 3:8] = [8, 16, 16, 24, 32]
        fills[1, 3] = 16
        rule = Relation(3, 5, 1, 3, 0, 8, 100)
        when = np.array([166, 192, 200, 165])
        args = (fills, [rule, rule], np.arange(1, 5), np.full(4, 10), when, 10, 1,
                np.array([False, True, False, False]), np.ones(4),
                np.array([True, True]), np.array([False, True]))
        all_fills, conventional, other, btu = capacity(*args)
        self.assertEqual([all_fills[k] for k in ("edges", "multi_fills", "field",
                                                  "k1", "k2", "extra_k1", "extra_k2")],
                         [4, 1, 3, 2, 3, 1, 2])
        self.assertEqual(conventional["k1"], 1)
        self.assertEqual(other["field"], 0)
        self.assertEqual(btu["field"], 1)
        self.assertEqual(btu["extra_k1"], 0)


if __name__ == "__main__":
    unittest.main()
