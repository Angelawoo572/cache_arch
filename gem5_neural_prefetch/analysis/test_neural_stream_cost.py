"""Check the streaming storage and cadence formulas against explicit small designs."""

import unittest
from itertools import product

from neural_stream_cost import ENGINE, estimate


def design(family, d=3, c=2, bits=8):
    seq = family in ("tcn", "shuffled")
    tree = family == "tree"
    return {
        "id": "example",
        "seed": 1,
        "arch": "tcn" if seq else family,
        "family": family,
        "tag": f"u{d + 1}",
        "history": 2**d if seq else 0,
        "kernel": 2 if seq else 0,
        "depth": d if seq else 6 if tree else 0,
        "channels": c if seq else 0,
        "hidden": 0 if tree else 8,
        "heads": 2,
        "bits": bits,
        "nodes": 103 if tree else 0,
        "features": 21,
        "seq_features": 8 if seq else 0,
    }


class CostTest(unittest.TestCase):
    def test_publication(self):
        for family in ("tree", "mlp", "tcn", "shuffled"):
            row = estimate(design(family))
            self.assertEqual((row["update_cycles"], row["update_ii"]), (4, 1))
            self.assertEqual(row["bits_32"], row["indicator_bits_32"] + ENGINE)
            self.assertEqual(row["bytes_32"], (row["bits_32"] + 7) // 8)
            self.assertEqual(row["ii_pipe"], 1)
        row = estimate(design("tcn") | {"tag": "u4"})
        self.assertEqual(row["forwarding_bits"], 4 * 327)
        with self.assertRaises(ValueError):
            estimate(design("tcn") | {"tag": "u3"})

    def test_controls(self):
        tree = estimate(design("tree"))
        self.assertEqual(tree["model_bits"], 103 * (1 + 2 * 7 + 5 + 16))
        self.assertEqual((tree["query_macs"], tree["cycles_32"], tree["ii_32"]), (0, 8, 1))
        mlp = estimate(design("mlp"))
        self.assertEqual(mlp["query_macs"], 21 * 8 + 8 * 2)
        self.assertEqual((mlp["cycles_32"], mlp["ii_32"]), (9, 7))
        self.assertEqual(mlp["model_bits"], 184 * 8 + 10 * 32 + 16 + 257 * 8)
        for r in (tree, mlp):
            self.assertEqual(r["update_macs"], 0)
            self.assertEqual(r["model_bits"], r["model_lut_bits"])
            self.assertEqual(r["bits_32"], r["bits_split"])
            self.assertEqual(r["table_row_bits"], 327)

    def test_incremental(self):
        row = estimate(design("tcn"))
        self.assertEqual(row["query_macs"], (21 + 2) * 8 + 8 * 2)
        self.assertEqual((row["cycles_32"], row["ii_32"]), (9, 7))
        self.assertEqual(row["temporal_row_bits"], 21 + 2 + 2 * 8 * (2 + 4 + 1))
        self.assertEqual(row["update_macs"], 32 + 8 + 8)
        self.assertEqual(row["update_lut_macs"], 4 + 8 + 8)
        self.assertEqual(row["update_lut_bits"], 4 * (32 * 18 + 26 * 15))
        self.assertEqual(row["update_lut_ports"], 6)
        self.assertEqual(row["update_lut_read_bits"], 4 * (18 + 15 + 15))
        self.assertEqual(row["split_query_lanes"], 12)
        self.assertGreater(row["ii_split"], row["ii_32"])
        self.assertEqual(row["model_lut_bits"], row["model_bits"] - 28 * 8 + row["update_lut_bits"])

    def test_grid(self):
        for d, c, b in product((2, 3, 4), (2, 4), (4, 8)):
            with self.subTest(depth=d, channels=c, bits=b):
                row = estimate(design("tcn", d, c, b))
                control = estimate(design("shuffled", d, c, b))
                self.assertEqual(row["update_cycles"], d + 1)
                self.assertEqual(row["update_macs"], 16 * c + 2 * c * c * (d - 1))
                self.assertEqual(row["update_lut_macs"], 2 * c + 2 * c * c * (d - 1))
                self.assertEqual(row["query_macs"], (21 + c) * 8 + 16)
                self.assertEqual(row["weights"], row["query_macs"] + row["update_macs"])
                self.assertEqual(row["ii_split"] == "", c == 4)
                self.assertEqual(control["update_macs"], 0)
                self.assertEqual(control["query_lut_bits"], row["update_lut_bits"])
                self.assertEqual(control["query_lut_reads"], 6 * 2 ** (d - 1))
                self.assertEqual(control["query_lut_ports_32"], 12 if c == 2 else 6)
                self.assertEqual(
                    control["query_lut_macs"],
                    control["query_macs"] - 14 * c * 2 ** (d - 1),
                )
                self.assertGreater(control["bits_32_lut"], control["bits_32"])
                self.assertEqual(control["temporal_row_bits"], 16 * 2**d)
                macs = 2 ** (d - 1) * 16 * c + (2 ** (d - 1) - 1) * 2 * c * c
                self.assertEqual(control["query_macs"], macs + row["query_macs"])
                for key in (
                    "ii_32",
                    "cycles_32",
                    "bytes_32",
                    "query_macs",
                    "update_macs",
                ):
                    self.assertEqual(control["matched_" + key], row[key])
                self.assertGreater(control["ii_32"], row["ii_32"])


if __name__ == "__main__":
    unittest.main()
