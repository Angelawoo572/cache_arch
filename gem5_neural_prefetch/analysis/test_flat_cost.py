"""Check the history payload and both schedules against the published scalar MLP."""

import unittest
from itertools import product

from flat_cost import estimate
from neural_cost import REPORT, read


class FlatCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mlp = next(r for r in read(REPORT / "fitted.csv") if r["family"] == "mlp")
        cls.mlp["name"] = "mlp"

    def test_prior(self):
        old = next(r for r in read(REPORT / "stream_cost.csv") if r["family"] == "mlp")
        new = estimate(self.mlp)
        for key in old.keys() & new.keys():
            self.assertEqual(str(new[key]), old[key], key)

    def test_reduced_scalar_branch(self):
        row = {
            **self.mlp,
            "arch": "flat",
            "family": "flat",
            "features": 14,
            "history": 4,
            "seq_features": 8,
            "hidden": 4,
        }
        reduced = estimate(row)
        self.assertEqual(reduced["query_inputs"], 46)
        self.assertEqual(reduced["query_macs"], 192)
        self.assertEqual((reduced["cycles_32"], reduced["ii_32"]), (9, 7))
        self.assertEqual(reduced["history_bits"], 2048)

    def test_widths(self):
        for span, hidden, bits in product((1, 2, 4, 8, 16), (4, 8, 16), (4, 8)):
            with self.subTest(span=span, hidden=hidden, bits=bits):
                row = {
                    **self.mlp,
                    "arch": "flat",
                    "family": "flat",
                    "history": span,
                    "seq_features": 8,
                    "hidden": hidden,
                    "bits": bits,
                }
                result = estimate(row)
                width = 21 + span * 8
                weights = (width + 2) * hidden
                model = weights * bits + (hidden + 2) * 32 + 16 + 257 * 8
                self.assertEqual(result["query_inputs"], width)
                self.assertEqual(result["query_macs"], weights)
                self.assertEqual(result["model_bits"], model)
                self.assertEqual(result["update_macs"], 0)
                self.assertEqual(result["history_bits"], 16 * span * 32)
                self.assertEqual(result["table_row_bits"], 327 + 16 * span)
                self.assertEqual(result["state_bits"], 16898 + 16 * span * 32)

                # Mask padding and incomplete last groups still consume whole cycles.
                out_groups = (hidden + 7) // 8
                first_groups = 3 + span
                ii = first_groups * (hidden // 4) + out_groups
                self.assertEqual((result["cycles_32"], result["ii_32"]), (ii + 2, ii))
                self.assertEqual(result["cycles_pipe"], first_groups + out_groups + 2)
                self.assertEqual(result["ii_pipe"], 1)
                self.assertEqual(result["pipe_lanes"], 8 * (first_groups * hidden + 2 * out_groups))
                for schedule in ("32", "pipe"):
                    indicator = (
                        result["state_bits"]
                        + model
                        + result[f"scratch_bits_{schedule}"]
                        + 595 * result[f"held_events_{schedule}"]
                    )
                    self.assertEqual(result[f"indicator_bits_{schedule}"], indicator)
                    self.assertEqual(result[f"bits_{schedule}"], 44021 + indicator)
                    self.assertEqual(result[f"bytes_{schedule}"], (44021 + indicator + 7) // 8)


if __name__ == "__main__":
    unittest.main()
