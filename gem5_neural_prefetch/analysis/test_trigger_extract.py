"""Protocol tests for the Fast-only M11 replay data."""

import unittest

import numpy as np
from trigger_extract import UNSET, pack, pack_fills


class Extraction(unittest.TestCase):
    def test_load_fields(self):
        a = np.array([[0, 0x2345, 0xCABC, 4, 33], [1, 22, 0xA010, 0x210, 42]], dtype="<u8")
        t = np.array(
            [[50, 0x2ABC, 5, 6, 40, 200, 101, 231, 1], [52, 0x2010, 2, 3, 41, 56, 231, 251, 0]],
            dtype="<u8",
        )
        data = pack(a, t, np.array([51, 8], np.uint8))
        self.assertEqual(data.dtype.str, "<u8")
        self.assertTrue(data.flags.c_contiguous)
        self.assertEqual(data.strides, (80, 8))
        np.testing.assert_array_equal(
            data[0], [0x2345, 0xCABC, 0x2ABC, 33, 4, 40, 231, 160, 99, 51]
        )
        np.testing.assert_array_equal(data[1], [22, 0xA010, 0x2010, 42, 0, 41, 251, 15, 0, 8])

    def test_absent_address_value_or_timestamp(self):
        a = np.zeros((4, 5), dtype="<u8")
        a[:, 2] = 0xE0A0
        a[:, 3] = [8, 0x404, 3, 0x108]
        t = np.zeros((4, 9), dtype="<u8")
        t[:, 1] = [UNSET, 0x230E, 0xF0A0, 0xF0A0]
        t[:, 4] = [UNSET, 14, 16, 40]
        t[:, 5] = [0, 0, 18, 16]
        t[:, 7] = 20
        rows = pack(a, t, np.zeros(4, dtype=np.uint8))
        np.testing.assert_array_equal(rows[:, 2], np.array([UNSET, UNSET, 0xF0A0, 0xF0A0], "<u8"))
        np.testing.assert_array_equal(rows[:, 4], [8, 0, 0, 8])
        np.testing.assert_array_equal(rows[:, 5], [0, 14, 16, 0])
        np.testing.assert_array_equal(rows[:, 7], [0, 0, 2, 0])

    def test_fill_address_and_payload(self):
        data = np.arange(33, dtype="<u8").reshape(3, 11)
        data[:, 0] = [137, 137, 138]
        data[:, 1] = [9, 8, 7]
        arrivals = pack_fills(data, np.array([False, True, True]))
        self.assertTrue(arrivals.flags.c_contiguous)
        self.assertEqual(arrivals.shape, (2, 10))
        np.testing.assert_array_equal(arrivals[:, 0], [137, 138])
        np.testing.assert_array_equal(arrivals[:, 1], [512, 448])
        np.testing.assert_array_equal(arrivals[:, 2:], data[1:, 3:])


if __name__ == "__main__":
    unittest.main()
