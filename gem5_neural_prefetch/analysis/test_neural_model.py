"""Check the causal history, BCE gradients and integer paths independently."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import neural_data as data
import numpy as np
from neural_model import Spec, forward, gradient, init, integer, pack
from neural_search import FAMILIES, leaders, tree_x
from numpy.testing import assert_allclose, assert_array_equal


def tcn(k, d):
    return Spec("tcn", history=k**d, kernel=k, depth=d, channels=2, hidden=3)


MODELS = (Spec("mlp", hidden=3), Spec("flat", history=4, hidden=3), tcn(2, 3), tcn(3, 2))


def scalar_score(spec, packed, x, h, fusion_only=False):
    """One prediction with Python integer MACs and ties-to-even rounding."""

    def quant(values, bits):
        return [max(-128, min(127, round(float(a) * (1 << bits)))) for a in values]

    def layer(values, i, last=False):
        w, bias, shift = packed[i]
        out = []
        for col, b in zip(w.T, bias):
            acc = int(b) + sum(a * int(k) for a, k in zip(values, col, strict=True))
            out.append(min(128, max(-128 if last else 0, round(acc * 2.0**shift))))
        return out

    seq = [quant(row, 7) for row in h]
    for i in range(spec.depth):
        seq = [
            layer([v for step in seq[j : j + spec.kernel] for v in step], i)
            for j in range(0, len(seq), spec.kernel)
        ]
    fused = quant(x, 5 if spec.depth or fusion_only else 7) + [v for step in seq for v in step]
    logits = layer(layer(fused, -2), -1, True)
    return [round(255 / (1 + math.exp(-v / 16))) for v in logits]


class ModelTests(unittest.TestCase):
    def inputs(self, spec):
        rng = np.random.default_rng(311)
        x = rng.uniform(-1, 1, (5, 3))
        h = rng.uniform(-1, 1, (5, spec.history, 2))
        y = rng.uniform(0, 1, (5, 2))
        params = init(spec, x, h, y, rng)
        return x, h, y, params

    def test_bce_gradient(self):
        for spec in MODELS:
            x, h, y, weights = self.inputs(spec)
            # Keep each layer away from clipping kinks during central differences.
            params = [
                w.astype(float) * 0.12 if w.ndim == 2 else np.full(w.shape, 0.6) for w in weights
            ]
            prob, cache = forward(spec, params, x, h, train=True)
            grads = gradient(spec, params, cache, y, prob)

            def loss(spec=spec, params=params, x=x, h=h, y=y):
                p, _ = forward(spec, params, x, h)
                return -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()

            eps = 1e-6
            for w, g in zip(params, grads, strict=True):
                with self.subTest(spec=spec, shape=w.shape):
                    numerical = np.empty_like(w)
                    for idx in np.ndindex(w.shape):
                        a = w[idx]
                        w[idx] = a + eps
                        plus = loss()
                        w[idx] = a - eps
                        numerical[idx] = (plus - loss()) / (2 * eps)
                        w[idx] = a
                    assert_allclose(g, numerical, atol=1e-9, rtol=1e-5)

    def test_dilated_convolution(self):
        # Evaluate every output tick directly, including the zero-padded prefix.
        for spec in (tcn(2, 4), tcn(3, 2)):
            x, _, _, params = self.inputs(spec)
            rng = np.random.default_rng(9)
            history = np.vstack([np.zeros((spec.history - 1, 2)), rng.normal(size=(19, 2))])
            x = np.repeat(x[:1], 19, axis=0)
            slices = np.stack([history[j : j + spec.history] for j in range(len(x))])
            actual = forward(spec, params, x, slices)[0]
            a = history
            k = spec.kernel
            for level in range(spec.depth):
                step = k**level
                values = []
                for t in range((k - 1) * step, len(a)):
                    taps = np.concatenate([a[t - j * step] for j in reversed(range(k))])
                    values.append(np.clip(taps @ params[2 * level] + params[2 * level + 1], 0, 4))
                a = np.stack(values)
            fused = np.column_stack((x, a))
            hidden = np.clip(fused @ params[-4] + params[-3], 0, 4)
            expect = 1 / (1 + np.exp(-(hidden @ params[-2] + params[-1])))
            assert_allclose(actual, expect, atol=1e-12)
            self.assertGreater(float(np.ptp(expect)), 0)

    def test_integer_scores(self):
        for spec in MODELS:
            x, h, _, params = self.inputs(spec)
            x[0] = [-1, 1, 2.5 / 128]
            for bits in (4, 8):
                with self.subTest(spec=spec, bits=bits):
                    packed = pack(params, bits)
                    for w, bias, _ in packed:
                        self.assertLessEqual(int(abs(w.astype(int)).max()), (1 << (bits - 1)) - 1)
                        self.assertLess(int(abs(bias.astype(int)).max()), 2**22)
                    expected = [scalar_score(spec, packed, a, b) for a, b in zip(x, h)]
                    for exact in (True, False):
                        scores = integer(spec, packed, x, h, exact=exact)
                        self.assertEqual(scores.dtype, np.uint8)
                        assert_array_equal(scores, expected)

    def test_matched_mlp_uses_q35(self):
        spec = Spec("mlp", hidden=3)
        x, h, _, params = self.inputs(spec)
        for bits in (4, 8):
            packed = pack(params, bits, fusion_only=True)
            expected = [scalar_score(spec, packed, a, b, True) for a, b in zip(x, h)]
            assert_array_equal(integer(spec, packed, x, h, fusion_only=True), expected)

    def test_bias_and_output_saturation(self):
        # Even all-zero input weights must leave a representable bias.
        params = [
            np.zeros((1, 1)),
            np.array([0.5]),
            np.array([[1.0, -1.0, 0.0, 0.0]]),
            np.array([0.0, 0.0, 20.0, -20.0]),
        ]
        for bits in (4, 8):
            with np.errstate(all="raise"):
                q = integer(Spec("mlp"), pack(params, bits), np.zeros((1, 1)), None)
            assert_array_equal(q, [[159, 96, 255, 0]])


class DataTests(unittest.TestCase):
    def test_feature_units_and_history_padding(self):
        raw = np.zeros((3, 32), np.uint16)
        raw[:, 0] = [0, 1, 2]
        raw[:, 5] = [1, 128, 255]
        raw[:, 15] = [0, 63, 4095]
        seq = np.zeros((3, 16, 8), np.uint8)
        seq[:, :, 7] = 128
        seq[:, 0, 0] = 1
        seq[:, -1] = [1, 1, 0, 1, 0, 6, 12, 64]
        spec = tcn(2, 2)
        x, h = data.features(spec, raw, seq)
        assert_array_equal(x[:, :3], np.eye(3))
        assert_array_equal(x[:, 3 + data.CORE.index(5)], [-127 / 128, 0, 127 / 128])
        assert_array_equal(x[:, 3 + data.CORE.index(15)], [0, 0.5, 1])
        self.assertEqual(h.shape, (3, 4, 8))
        assert_array_equal(h[:, :-1], 0)
        assert_array_equal(h[0, -1], [1, 1, 0, 1, 0, 0.5, 1, -0.5])
        for name, mask in data.MASKS.items():
            _, masked = data.features(replace(spec, inputs=name), raw, seq)
            assert_array_equal(masked, np.delete(h, mask, axis=2))
        _, reverse = data.features(replace(spec, inputs="reversed"), raw, seq)
        assert_array_equal(reverse, h[:, ::-1])
        assert_array_equal(tree_x(x, h)[0, -8:], [127, 127, 0, 127, 0, 64, 127, -64])

    def test_embargo_and_tied_ticks(self):
        # At tick 100, the complete 4-cycle label horizon must precede validation.
        tick = np.array([5, 10, 91, 92, 100, 100, 101, 115], dtype=np.uint64)
        cfg = {"horizon": 4, "train_fraction": 0.625, "screen_per_window": 3}
        with (
            patch.dict(data.CFG, cfg),
            patch.object(data, "windows", return_value=[{"window": "w", "period": 2}]),
            patch.object(data, "arrays", return_value={"tick": tick}),
            patch.object(np, "fromfile", return_value=np.arange(len(tick))),
        ):
            assert_array_equal(data.subset("w", "fit"), [0, 1, 2])
            assert_array_equal(data.subset("w", "prefix"), [0, 1, 2])
            assert_array_equal(data.subset("w", "dev"), [4, 5, 6, 7])

    def test_heads_and_quantized_selection(self):
        truth = {"gap": [1, 0], "credit": [0.125, 0.5]}
        assert_array_equal(
            data.labels(Spec("mlp", label="credit+gap"), truth), [[0.125, 1], [0.5, 0]]
        )
        rows = [
            {"arch": a, "bits": b, "merit": s}
            for a in FAMILIES
            for b, s in [(4, 0.8), (8, 0.7), (32, 0.9)]
        ]
        self.assertTrue(all(r["bits"] == 4 for r in leaders(rows).values()))


if __name__ == "__main__":
    unittest.main()
