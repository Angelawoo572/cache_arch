"""Cross-check the incremental C++ bank against explicit full-history rescoring."""

import subprocess
import unittest

import numpy as np
from address_data import EARLY, FROZEN, SEEDS
from address_temporal import pack
from distance_encoders import encode
from stream_a_data import OUT, WORK, read
from stream_a_diagnostics import unpack
from stream_a_fit import Arch, backward, forward
from stream_a_select import export


def shuffle(seed, a):
    result = a.copy()
    for i in range(len(a) - 1, 0, -1):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        result[[i, seed % (i + 1)]] = result[[seed % (i + 1), i]]
    return result, seed


def oracle(a, weights, rng, seed):
    queue = []
    slots = 3
    recent = np.zeros((slots, a.steps, len(a.idx(True))), "f")
    published = recent.copy()
    rows = []
    reference = []
    at = ready = reads = updates = drops = peak = 0
    for i in range(800):
        slot = rng.integers(slots)
        at += int(rng.integers(1, 6))
        ready = max(ready + 1, at + int(rng.integers(0, 52)))
        reset = int(i % 11 == 0)
        available = int(i % 17 != 0)
        if reset:
            recent[slot].fill(0)
            published[slot].fill(0)
            queue = [q for q in queue if q[0] != slot]
        while queue and queue[0][1] < at:
            j, _, tap = queue.pop(0)
            published[j] = tap
        x = rng.integers(-127, 128, a.b + 3)
        gap, late = rng.integers(2, size=2)
        interval = rng.integers(13)
        rows.append(
            " ".join(map(str, (at, slot, ready, reset, available, gap, late, interval, len(x), *x)))
        )
        if available:
            reads += 1
            v = np.append(x, [127 * gap, 127 * late, (interval * 127 + 6) // 12]).astype("f") / 127
            scores = forward(a, weights, v[None, a.idx(False)], published[slot : slot + 1], True)[
                0
            ][0]
            action = scores[:-1].argmax()
            margin = scores[action] - scores[-1]
            if a.steps and len(queue) < FROZEN["gate"]["queue"]:
                recent[slot, :-1] = recent[slot, 1:]
                recent[slot, -1] = v[a.idx(True)]
                tap = recent[slot].copy()
                if a.shuffled:
                    tap, seed = shuffle(seed, tap)
                queue.append((slot, ready, tap))
                updates += 1
                peak = max(peak, len(queue))
            elif a.steps:
                drops += 1
        else:
            action, margin = 0, -257
        reference.append((action, margin, updates, drops, reads, peak))
    return "\n".join(rows) + "\n", np.array(reference)


class TestCausalStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                "-fsanitize=undefined",
                "-fsanitize-undefined-trap-on-error",
                "-D_GLIBCXX_ASSERTIONS",
                "analysis/test_stream_a.cc",
                "-o",
                WORK / "test_stream_a",
            ],
            check=True,
        )

    def test_integer_parity(self):
        for steps in (0, 2, 4, 8):
            for mixed in (False, True):
                for unordered in (False, True) if steps else (False,):
                    a = Arch(
                        3 if mixed else 0,
                        steps,
                        (4 if mixed else 2) if steps else 0,
                        4 if mixed else 0,
                        "full" if mixed else "base",
                        unordered,
                    )
                    with self.subTest(a=a):
                        seed = 811
                        rng = np.random.default_rng(seed)
                        params = []
                        for d, n in a.shape():
                            params.extend([rng.normal(0, 0.48, (d, n)), rng.normal(0.1, 0.12, n)])
                        weights = pack(params)
                        r = {
                            **vars(a),
                            "latency": a.cost()["latency"],
                            "seed": seed,
                            "image": encode(weights),
                        }
                        path = export(r, WORK / "test_image.txt")
                        rows, expected = oracle(a, weights, rng, seed)
                        result = subprocess.run(
                            [WORK / "test_stream_a", path],
                            input=rows,
                            text=True,
                            capture_output=True,
                            check=True,
                        )
                        got = np.fromstring(result.stdout, dtype="i8", sep=" ").reshape(-1, 6)
                        np.testing.assert_array_equal(got, expected)
                        if steps:
                            self.assertGreater(expected[-1, 3], 0)

    def test_weighted_gradient(self):
        a = Arch(0, 8, 2, 4)
        rng = np.random.default_rng(17)
        params = []
        for d, n in a.shape():
            params.extend([rng.uniform(-0.1, 0.1, (d, n)), rng.uniform(0.3, 0.8, n)])
        x = rng.uniform(-1, 1, (12, len(a.idx(False))))
        h = rng.uniform(-1, 1, (12, a.steps, len(a.idx(True))))
        y = rng.random((12, a.b + 1))
        z, cache = forward(a, params, x, h)
        grads = backward(a, params, cache, z, y)

        def loss():
            score, _ = forward(a, params, x, h)
            logp = score - np.log(np.exp(score).sum(1, keepdims=True))
            return -(y * logp).sum() / len(y)

        eps = 1e-5
        for v, g in zip(params, grads, strict=True):
            direction = rng.normal(size=v.shape)
            v += eps * direction
            left = loss()
            v -= 2 * eps * direction
            right = loss()
            v += eps * direction
            self.assertAlmostEqual(
                (left - right) / (2 * eps), float((g * direction).sum()), places=7
            )

    @unittest.skipUnless((OUT / "selected.csv").exists(), "requires published A decisions")
    def test_release(self):
        feasible = [r for r in read("choice") if int(r["feasible"])]
        winner = max(
            feasible, key=lambda r: (float(r["net"]), float(r["ticks"]), -float(r["proposals"]))
        )
        self.assertEqual(winner["selected"], "1")
        for name in (
            "selected",
            "compact",
            "scalar",
            "shuffle",
            "shuffle_full",
            "omit",
            "scalar_omit",
            "compact_omit",
            "residual",
            "qat",
        ):
            rows = read(name)
            folds = {w.split("_")[1] for w in EARLY} if name.endswith("omit") else {"none"}
            self.assertCountEqual(
                [(int(r["seed"]), r["omitted"]) for r in rows],
                [(s, held) for s in SEEDS for held in folds],
            )
            for r in rows:
                a, params = unpack(r)
                for w, b, e in params:
                    self.assertTrue(e <= 0)
                    self.assertEqual(len(b), w.shape[1])
                self.assertEqual(a.cost()["model_bytes"], int(r["model_bytes"]))
                if name == "selected":
                    self.assertEqual(
                        f"{a.key}_{r['lr']}_{r['epoch']}@{r['method']}", winner["variant"]
                    )


if __name__ == "__main__":
    unittest.main()
