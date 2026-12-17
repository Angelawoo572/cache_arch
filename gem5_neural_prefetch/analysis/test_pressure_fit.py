"""Directed checks for matched cycle labels and fixed-point gate calibration."""

import unittest

import numpy as np
from pressure_fit import INDEX, PERIODS, ROW, choose_cut, fit, metrics, score, split


class PressureTest(unittest.TestCase):
    def setUp(self):
        pair = np.zeros((128, 2, 9), dtype="i8")
        t = np.arange(len(pair))
        pair[:, 0, 0] = t + 100
        pair[:, 1, 0] = 151
        pair[:, 0, 1:] = t[:, None]
        pair[:, 1, 1:] = 127 - t[:, None]
        self.pair = pair

    def test_previous_mean_next_cycles(self):
        dev = split(self.pair, 4)["validate"]
        # The last quarter starts at 96. Use 108..111 for the first prediction
        # and 112..115 for its response. Both arms share one signed label.
        self.assertEqual(dev["x"][:2, 0].tolist(), [109, 17])
        self.assertEqual(dev["delta"][:2].tolist(), [250, 250])
        np.testing.assert_array_equal(dev["x"][:, 8:], 0)
        altered = self.pair.copy()
        altered[112:, :, 1:] = 0
        again = split(altered, 4)
        np.testing.assert_array_equal(dev[:2], again["validate"][:2])

    def test_shared_target_span_and_split_isolation(self):
        for period in PERIODS:
            data = split(self.pair, period)
            for name, lo, hi in [("train", 16, 64), ("calibrate", 80, 96), ("validate", 112, 128)]:
                rows = data[name]
                self.assertEqual(len(rows) * period, (hi - lo) * 2)
                self.assertEqual(rows["delta"][::2].sum(), sum(range(lo - 51, hi - 51)))
            alter = self.pair.copy()
            alter[96:] = 0
            for k in ("train", "calibrate"):
                np.testing.assert_array_equal(data[k], split(alter, period)[k])

    def test_whole_ties_and_constants(self):
        x = np.array([5, 4, 4, 0], dtype="i4")
        self.assertEqual(choose_cut(x, np.array([2, 10, -12, -1])), 5)
        self.assertEqual(choose_cut(x, np.array([2, 10, -1, -1])), 4)
        self.assertEqual(choose_cut(x, -np.ones(4)), np.iinfo("i4").max)
        self.assertEqual(choose_cut(x, np.ones(4)), np.iinfo("i4").min)

    def test_pair_is_counted_once(self):
        rows = np.zeros(6, dtype=ROW)
        rows["delta"] = np.repeat([9, -7, 0], 2)
        out = metrics(rows, np.array([1, 1, 1, 0, 0, 0]), 1)
        self.assertAlmostEqual(out["ap"], 2 / 3)
        self.assertEqual(out["gain_vs_parent"], 5.5)
        self.assertEqual(out["gain_vs_grant"], 3.5)
        self.assertEqual(out["gain_vs_best"], 3.5)
        self.assertEqual(out["oracle_vs_parent"], 9)
        self.assertEqual(out["ties"], 1)

    def test_mask_disables_live_inputs(self):
        data = split(self.pair, 1)
        for mask, off in [("blind", slice(0, 4)), ("pressure", slice(4, 8))]:
            ((_, image),) = fit(data["train"], mask, 2, 811, 0.01, [1])
            rows = data["validate"]
            changed = rows.copy()
            changed["x"][:, off] = 127 - rows["x"][:, off]
            np.testing.assert_array_equal(image[0][off], 0)
            np.testing.assert_array_equal(score(rows, INDEX, image), score(changed, INDEX, image))


if __name__ == "__main__":
    unittest.main()
