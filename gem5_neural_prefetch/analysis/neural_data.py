"""Bounded feature transforms and chronological selection splits."""

import csv
import json

import numpy as np
from indicator_data import RAW, STUDY, arrays, windows
from indicator_train import kernel, later, sampled

OUT = STUDY / "measurement/neural"
WORK = STUDY / "raw/neural"
CFG = json.loads((OUT / "design.json").read_text())
CORE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 23, 31]
CLOCK = {15, 16, 17, 18, 19, 20, 21, 22, 31}
FEEDBACK = {8, 9, 10, 11, 12, 13, 14, 22, 31}
ADDRESS = {3, 4, 5, 6}
SERVICE = {18, 19, 20, 21, 22}
FEATURES = {
    "core": CORE,
    "tiny": [3, 4, 8, 10, 11, 15, 16, 18, 20, 23, 31],
    "live": [3, 4, 8, 20, 23],
    "timing": sorted(CLOCK),
    "full": list(range(1, 32)),
    "no_time": [i for i in CORE if i not in CLOCK],
    "no_feedback": [i for i in CORE if i not in FEEDBACK],
    "no_address": [i for i in CORE if i not in ADDRESS],
    "no_service": [i for i in CORE if i not in SERVICE],
    "no_relation": [i for i in CORE if i != 23],
    "pc": CORE + [1, 2],
    "value": CORE + [25, 26],
    "pressure": CORE + [27, 28, 29, 30],
    "reversed": CORE,
    "unordered": CORE,
}
MASKS = {"no_time": [5, 6], "no_service": [6], "no_feedback": [1, 2, 3, 4], "no_address": [7]}
MAXIMUM = np.array(
    [
        2,
        65535,
        65535,
        8,
        63,
        128,
        15,
        16,
        1,
        1,
        8,
        8,
        16,
        16,
        16,
        12,
        12,
        12,
        12,
        12,
        12,
        255,
        12,
        16,
        16,
        255,
        64,
        64,
        64,
        64,
        64,
        12,
    ],
    "f",
)
LOG = np.floor(np.log2(np.arange(4096) + 1)).astype("f")


def features(spec, raw, seq):
    cols = FEATURES[spec.inputs]
    x = np.empty((len(raw), 3 + len(cols)), dtype="f")
    for t in range(3):
        x[:, t] = raw[:, 0] == t
    for j, k in enumerate(cols, 3):
        x[:, j] = LOG[raw[:, k]] if k in CLOCK and k != 21 else raw[:, k]
        if k == 5:
            x[:, j] -= 128
    x[:, 3:] /= MAXIMUM[cols]
    np.clip(x, -1, 1, out=x)
    h = np.empty((len(raw), 0, 0), dtype="f")
    if spec.history:
        h = seq[:, -spec.history :, :].astype("f", order="C")
        h[:, :, 5:7] /= 12
        h[:, :, 7] = (h[:, :, 7] - 128) / 128
        if spec.inputs in MASKS:
            h = np.delete(h, MASKS[spec.inputs], axis=2)
        if spec.inputs == "unordered":
            h[:] = np.mean(h, axis=1, keepdims=True)
        if spec.inputs == "reversed":
            h = h[:, ::-1].copy()
    return x, h


def labels(spec, truth):
    return np.column_stack([truth[k] for k in spec.label.split("+")]).astype("f")


def subset(w, split):
    if split == "full":
        return slice(None)
    r = next(r for r in windows() if r["window"] == w)
    ids = np.fromfile(RAW / w / "sample.bin", "<u4")
    ticks = arrays(w)["tick"][ids]
    edge = ticks[int(len(ids) * CFG["train_fraction"])]
    if split in ("fit", "prefix"):
        eligible = np.flatnonzero(ticks + int(r["period"]) * CFG["horizon"] < edge)
        if split == "prefix":
            return eligible
        ids = np.random.default_rng(CFG["seed"]).choice(
            eligible, CFG["screen_per_window"], replace=False
        )
        return np.sort(ids)
    return np.flatnonzero(ticks >= edge)


def load_window(w, tag, split):
    x, y = sampled(w, tag)
    ids = subset(w, split)
    h = np.fromfile(WORK / w / ("seq" + tag + ".bin"), "u1").reshape(len(x), 16, 8)
    return x[ids], h[ids], {k: v[ids] for k, v in y.items()}


def collect(spec, blocks):
    raw = np.concatenate([x for x, h, y in blocks])
    seq = np.concatenate([h for x, h, y in blocks]) if spec.history else None
    x, h = features(spec, raw, seq)
    y = np.concatenate([labels(spec, t) for a, b, t in blocks])
    return x, h, y


def names(late=False, omit=None):
    return [
        r["window"] for r in windows() if later(r["window"]) == late and kernel(r["window"]) != omit
    ]


def write(file, rows):
    with (OUT / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
