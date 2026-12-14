import unittest

import numpy as np
from indicator_bins import cuts, decode, decoder, mass, targets


class LeadBins(unittest.TestCase):
    def test_gaps_use_inclusive_upper_edges_and_none_uses_no_mass(self):
        lead = np.array([0, 1, 2, 3, 4, 0, 5, 6, 7, 8])
        np.testing.assert_array_equal(cuts(lead, 16), [1, 2, 3, 4, 5, 6, 7, 16])
        cdf = targets(lead, np.array([4, 16]))
        np.testing.assert_array_equal(cdf[[0, 4, 6]], [[0, 0], [1, 1], [0, 1]])

    def test_rounded_cdf_has_no_negative_mass_and_preserves_gap(self):
        p = np.array([[80, 90], [0, 0], [255, 255]], np.uint8)
        np.testing.assert_array_equal(mass(p), [[80, 10], [0, 0], [255, 0]])
        tap = np.repeat(np.arange(3), 3)
        y = np.tile([[0, 0], [4, 8], [9, 3]], (3, 1))
        lut = decoder(tap, y, np.array([4, 10]), np.array([4, 10]), y[:, 0] > y[:, 1])
        out = decode(np.arange(3), p, lut)
        np.testing.assert_array_equal(out, [[80, 90, 10], [0, 0, 0], [255, 255, 0]])


if __name__ == "__main__":
    unittest.main()
