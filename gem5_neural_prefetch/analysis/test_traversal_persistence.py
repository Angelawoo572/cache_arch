import unittest
import numpy as np

from traversal_persistence import partition


class Persistence(unittest.TestCase):
    def test_partition(self):
        ys = np.array([[1, 2, 1, 2, 3, 3], [0, 1, 1, 2, 0, 3], [2, 2, 2, 3, 3, 3]])
        masks = partition(ys)
        np.testing.assert_array_equal(masks["ever_timely"], [1, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(masks["always_residual"], [0, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(masks["other_no_timely"], [0, 0, 0, 1, 0, 1])
        np.testing.assert_array_equal(sum(masks.values()), np.ones(6))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            partition(np.array([[0, 1, 3, 4]]))


if __name__ == "__main__":
    unittest.main()
