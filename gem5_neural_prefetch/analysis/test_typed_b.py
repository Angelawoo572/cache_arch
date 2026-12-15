"""Test C++ logits and all thresholded choices, including the null key."""

import subprocess

import numpy as np
from address_data import EARLY, SEEDS
from discover_train import scores
from typed_b_data import MODELS, WORK, build, dump
from typed_b_fit import FRAME, evaluate, inputs, samples


def read(path):
    head, *matrices = path.read_text().splitlines()
    h, d, cut, *_ = map(int, head.split()[1:])
    q, k, z = [np.fromstring(s, sep=" ", dtype="i") for s in matrices]
    emb = np.zeros((h + 1, d), "i")
    emb[-1] = z
    return [q.reshape(8, d), k.reshape(8, d), emb], cut, h


def parity(f, path, p, h, cut):
    count = ((f["lag"] > 0) & (f["lag"] <= h)).sum(1)
    idx, margin = scores({"q": f["q"], "key": f["key"], "count": count}, p)
    idx[(count == 0) | (margin < cut)] = -1
    margin[count == 0] = 0
    raw = subprocess.check_output([WORK / "test_typed_b", path], input=f.tobytes())
    np.testing.assert_array_equal(
        np.frombuffer(raw, "i").reshape(-1, 2), np.column_stack((idx, margin))
    )


def check():
    build("test_typed_b")
    subprocess.run([WORK / "test_typed_b"], check=True)
    f = np.zeros(3, FRAME)
    f["lag"][:, :2] = [1, 8]
    f["trials"][:, :2] = [2, 2]
    f["exact"][:, :2] = [2, 1]
    f["gaps"][1, :2] = [0, 1]
    f["gaps"][2, :2] = [2, 1]
    y = inputs(f, 8, "useful")[2]
    np.testing.assert_allclose(y[:, [0, 1, -1]], [[0, 0, 1], [0, 1, 0], [2 / 3, 1 / 3, 0]])
    for seed in SEEDS:
        for omit in ["full", *sorted({w.split("_")[1] for w in EARLY})]:
            path = MODELS / f"{omit}_{seed}.txt"
            p, cut, h = read(path)
            f = samples("test", omit)
            parity(f, path, p, h, cut)
            yield dict(omit=omit, seed=seed, cpp_mismatches=0, **evaluate(f, p, cut))


if __name__ == "__main__":
    dump("heldout", check())
