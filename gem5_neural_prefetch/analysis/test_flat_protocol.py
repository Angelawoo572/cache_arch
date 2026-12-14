"""Protocol checks independent of workload scale."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from flat_report import DATA, only, reference, rows
from frozen_indicator import FILES, check_streams, digest, load
from neural_data import OUT
from neural_model import Spec, integer, pack
from neural_select import coded, infer


class FrozenTests(unittest.TestCase):
    def test_quantization_matches_one_dense_layer_input(self):
        rng = np.random.default_rng(117)
        for length in [1, 2, 4, 8, 16]:
            x = rng.uniform(-1, 1, (17, 21)).astype("f")
            h = rng.uniform(-1, 1, (17, length, 8)).astype("f")
            full = np.concatenate((x, h.reshape(len(x), -1)), axis=1)
            fit = [
                rng.normal(size=(full.shape[1], 8)),
                rng.normal(size=8),
                rng.normal(size=(8, 2)),
                rng.normal(size=2),
            ]
            flat = Spec("flat", history=length, hidden=8)
            q = infer(flat, coded(flat, fit, 8), 8, x, h)
            direct = integer(
                Spec("mlp", hidden=8),
                pack(fit, 8, fusion_only=True),
                full,
                None,
                exact=True,
                fusion_only=True,
            )
            np.testing.assert_array_equal(q, direct)

    def test_selected_snapshot(self):
        spec, _ = load()
        (winner,) = only(rows("selection"), selected=1)
        self.assertEqual(winner["name"], spec["name"])
        weights = DATA / "models" / f"{spec['name']}_{spec['seed']}.txt"
        self.assertEqual(digest(weights), spec["weights_sha256"])
        for scope in ["all", "nonPR"]:
            counts = set()
            for service in [-1, 128]:
                for _, result, gaps in reference(scope, service):
                    self.assertGreater(gaps, 0)
                    counts.add((result["reserved"], result["launch"], result["query"], gaps))
            self.assertEqual(len(counts), 1)

    def test_stream_change_detected(self):
        with TemporaryDirectory(dir=OUT.parents[1]) as d:
            base = Path(d)
            (base / "win").mkdir()
            for name in FILES:
                (base / "win" / name).write_bytes(b"abc")
            row = {"window": "win", "output_sha256": {n: digest(base / "win" / n) for n in FILES}}
            check_streams(row, base)
            (base / "win" / "gate.u8").write_bytes(b"acb")
            with self.assertRaises(ValueError):
                check_streams(row, base)

    def test_changed_weights_or_threshold(self):
        with TemporaryDirectory(dir=OUT.parents[1]) as d:
            base = Path(d)
            w = base / "weights.txt"
            w.write_text("fixed")
            data = {"gate": {"risk": 1}, "weights_sha256": digest(w), "source_sha256": {}}
            doc = base / "indicator.json"
            doc.write_text(json.dumps(data))
            (base / "indicator.sha256").write_text(digest(doc))
            load(base)
            w.write_text("changed")
            with self.assertRaises(ValueError):
                load(base)
            w.write_text("fixed")
            data["gate"]["risk"] += 1
            doc.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load(base)
