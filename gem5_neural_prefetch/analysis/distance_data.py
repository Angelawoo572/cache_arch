"""Causal per-PC distance features and shared-credit labels at admitted commits."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
from address_data import (
    CFG,
    EARLY,
    FROZEN,
    LATER,
    WINDOWS,
    boundary,
    labels,
    target_edges,
)
from address_history import NAMES, read_history
from indicator_data import arrays
from rebook import WORK, compile_unit


@dataclass(frozen=True)
class Bank:
    bins: int
    width: int
    step: int
    depth: int
    decay: int

    @property
    def key(self):
        return "b" + "_".join(map(str, self.params()))

    def params(self):
        return self.bins, self.width, self.step, self.depth, self.decay

    def matrix(self):
        d = np.arange(1, 65)
        start = 1 + np.arange(self.bins)[:, None] * self.step
        m = ((d >= start) & (d < start + self.width)).T.astype("f")
        return m / np.maximum(1, m.sum(1, keepdims=True))

    def bits(self):
        # Byte counters, circular position and occupancy. Each valid stamp
        # includes virtual line, trigger and handoff cycle, delta and reward.
        return FROZEN["state"]["slots"] * (
            64
            + 8 * self.bins
            + 2 * self.depth.bit_length()
            + self.decay.bit_length()
            + self.depth * (41 + 32 + 32 + 8 + 1)
        )


def layouts():
    for b, w, overlap, h, d in product([4, 8, 16], [2, 4, 8], [1, 2], [4, 16, 32], [4, 16]):
        if w + (b - 1) * w // overlap <= 64:
            yield Bank(b, w, w // overlap, h, d)


CONTROL = Bank(8, 4, 4, 16, 4)


def data(w):
    r, e, g, a = labels(w)
    meta, x, _ = read_history(w)
    d = WORK / w
    x[:, [NAMES.index("byte_delta"), NAMES.index("event_service")]].astype("<i2").tofile(
        d / "fields.bin"
    )
    t = meta["tick"]
    horizon = FROZEN["horizon"] * WINDOWS[w]["period"]
    end = int(arrays(w)["tick"][-1])
    split = (
        {"test": t + horizon < end}
        if w in LATER
        else {"train": t + horizon < boundary(w), "dev": (t >= boundary(w)) & (t + horizon < end)}
    )
    ids = []
    for j, (tag, mask) in enumerate(split.items()):
        eligible = np.flatnonzero(mask)
        sample = np.random.default_rng(CFG["seed"] + list(WINDOWS).index(w) + 100 * j).choice(
            eligible, min(8192, len(eligible)), replace=False
        )
        sample.sort()
        b, y, v = target_edges("credit", e, g, a, mask)
        rev = np.full(len(r), -1, "i")
        rev[sample] = np.arange(len(sample))
        take = (rev[b] >= 0) & (y < 64)
        result = np.zeros((len(sample), 64), "f")
        np.add.at(result, (rev[b[take]], y[take]), v[take])
        np.savez(d / (tag + "_direct.npz"), y=result, ids=sample, begin=len(ids))
        ids.extend(sample)
    np.array(ids, "<u4").tofile(d / "sample.u32")


def extract(w, settings, history, initial):
    if initial:
        data(w)
    text = "".join(
        " ".join(map(str, [s.key + ("_hist" if history else ""), *s.params(), history])) + "\n"
        for s in settings
    )
    subprocess.run(
        [
            WORK / "distance_inputs",
            w,
            str(FROZEN["state"]["slots"]),
            str(FROZEN["horizon"]),
            f"mlp{FROZEN['seed']}.i8",
        ],
        input=text,
        text=True,
        check=True,
    )
    print(w, len(settings), flush=True)


def sample(s, tag, history=0, omit=None):
    xs = []
    ys = []
    for w in LATER if tag == "test" else EARLY:
        if w.split("_")[1] == omit:
            continue
        d = WORK / w
        with np.load(d / (tag + "_direct.npz")) as z:
            y = z["y"]
            j = int(z["begin"])
        x = np.fromfile(d / (s.key + ("_hist" if history else "") + ".x"), "i1").reshape(
            -1, 1 + history, s.bins + 3
        )
        xs.append(x[j : j + len(y)])
        ys.append(y)
    weight = np.concatenate(ys) @ s.matrix()
    return np.concatenate(xs).astype("f") / 127, np.column_stack(
        [weight, weight.sum(1) == 0]
    ).astype("f")


def main(args):
    compile_unit("distance_inputs")
    if args.mode == "reference":
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda w: extract(w, [CONTROL], 8, True), WINDOWS))
        data = {}
        for tag in ["train", "dev", "test"]:
            x, y = sample(CONTROL, tag, 8)
            data["x_" + tag] = x[:, 0]
            data["history_" + tag] = x[:, 1:]
            data["y_" + tag] = y
            print(tag, len(y), int((y[:, -1] == 0).sum()))
        np.savez(WORK / "architecture.npz", **data)
    else:
        items = list(layouts())
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda w: extract(w, items, 0, False), EARLY))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("mode", choices=["reference", "grid"])
    main(p.parse_args())
