"""Export selected encoders to the causal replay and verify all logits against Python."""

import csv
import subprocess

import numpy as np
from distance_encoders import FROZEN, REPORT, WORK, Model, decode, forward, write
from rebook import compile_unit


def fixtures(slots):
    with np.load(WORK / "architecture.npz") as data:
        x = np.concatenate([data["x_" + s] for s in ("dev", "test")])
        h = np.concatenate([data["history_" + s] for s in ("dev", "test")])
    width = x.shape[1]
    prefix = np.zeros((len(x), 2), "i1")
    prefix[:, 0] = ord("s")
    snapshots = np.column_stack(
        (prefix, np.rint(127 * h.reshape(len(x), -1)).astype("i1"), np.rint(127 * x).astype("i1"))
    )
    # Rotate slots while aliasing some PCs. Reset events see an empty history.
    rng = np.random.default_rng(971)
    n = slots * 64
    raw = rng.integers(-127, 128, (n, width), dtype="i1")
    slots_used = rng.integers(slots, size=n)
    reset = rng.random(n) < 0.1
    memory = np.zeros((slots, 8, width), "i1")
    history = np.zeros((n, 8, width), "i1")
    for i, j in enumerate(slots_used):
        if reset[i]:
            memory[j].fill(0)
        history[i] = memory[j]
        memory[j, :-1] = memory[j, 1:]
        memory[j, -1] = raw[i]
    stream = np.column_stack((np.where(reset, ord("r"), ord("c")), slots_used, raw)).astype("i1")
    return (
        np.vstack((raw.astype("f") / 127, x)),
        np.vstack((history.astype("f") / 127, h)),
        stream.tobytes() + snapshots.tobytes(),
    )


def main():
    compile_unit("test_distance_encoders")
    slots = FROZEN["state"]["slots"]
    x, h, request = fixtures(slots)
    with (REPORT / "encoders_weights.csv").open() as f:
        selected = list(csv.DictReader(f))
    rows = []
    for r in selected:
        img = decode(r["image"])
        s = Model(r["kind"], int(r["width"]), int(r["channels"]))
        cut = int(r["cut"])
        bins = len(img[-1][1]) - 1
        path = WORK / f"enc_{s.kind}_{r['seed']}.txt"
        with path.open("w") as f:
            print(s.kind, bins, s.width, s.channels, slots, cut, file=f)
            for w, b, e in img:
                print(e, *w.ravel(), *b, file=f)
        z, _ = forward(s, img, x, h, True, True)
        choice = z[:, :-1].argmax(1)
        choice[z[:, :-1].max(1) - z[:, -1] < cut] = bins
        out = subprocess.run(
            [WORK / "test_distance_encoders", path], input=request, capture_output=True, check=True
        )
        result = np.frombuffer(out.stdout, "<i2").reshape(len(x), -1)
        np.testing.assert_array_equal(result[:, :-1], z)
        np.testing.assert_array_equal(result[:, -1], choice)
        rows.append(
            {
                k: r[k]
                for k in [
                    "kind",
                    "seed",
                    "width",
                    "channels",
                    "cut",
                    "ii",
                    "latency",
                    "macs",
                    "model_bytes",
                    "history_bytes",
                ]
            }
            | {"file": path.name, "verified": len(x)}
        )
        print(path.name, len(x), flush=True)
    write("replay", rows)


if __name__ == "__main__":
    main()
