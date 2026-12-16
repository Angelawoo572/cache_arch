"""Score hypothetical future producer positions on the logged shadow timeline."""

import argparse
import subprocess

import numpy as np
from address_data import EARLY, FROZEN, LATER, SEEDS, WINDOWS
from brain_coverage import DATA
from route_trials import OUT, ROOT, STUDY, WORK, read, write

RAW = WORK / "fields"
RESULT = OUT / "fields"
HEADER = [
    ("x", "i1", 16),
    ("ordinal", "<u4"),
    ("split", "u1"),
    ("lane", "u1"),
    ("fanout", "u1"),
    ("width", "u1"),
    ("offset", "u1"),
    ("stride", "<i2"),
    ("pad", "u1"),
]
LABEL = np.dtype(
    [("fast", "<u4"), ("fast_slack", "<i4"), ("residual", "<u4"), ("residual_slack", "<i4")]
)
(orig,) = {int((ROOT / "b/models" / f"full_{s}.txt").read_text().split()[6]) for s in SEEDS}
# Sweep the previously screened powers of two, retaining nearby elements of
# the original index line and intermediate leads as selectable alternatives.
LEADS = np.unique(
    [
        orig // 4,
        orig // 2,
        orig * 3 // 4,
        orig - 4,
        orig,
        orig + 1,
        orig + 2,
        orig + 4,
        orig * 5 // 4,
        orig * 3 // 2,
        orig * 2,
        orig * 3,
    ]
).astype("i4")
ROW = np.dtype(HEADER + [("y", LABEL, len(LEADS))])
assert ROW.itemsize == 28 + 16 * len(LEADS)


def scaled(x, cap):
    return (np.minimum(x, cap) * 32 + cap // 2) // cap


def features(rows, leads=LEADS):
    raw = rows["x"].astype("i4")
    x = np.delete(raw, 4, 1).astype("i1")
    d = leads[None, :]
    ref = rows["offset"].astype("i4")[:, None]
    stride = rows["stride"].astype("i4")[:, None]
    addr = ref + stride * d
    offset = addr % 64
    lines = addr // 64
    # The hardware uses the same log buckets as the Indicator. These are
    # functions of the current root and past observations only.
    lg = scaled(np.floor(np.log2(1 + d)).astype("i4"), 12)
    margin = np.clip(lg + raw[:, 2:3] - raw[:, 9:10], -32, 32)
    key = np.stack(
        np.broadcast_arrays(
            scaled(d, int(d.max())),
            lg,
            np.sign(d - orig) * 32,
            scaled(offset, 63),
            32 * (lines == (ref + stride * orig) // 64),
            32 * (offset == 0),
            margin,
            32 * (d == orig),
        ),
        axis=-1,
    ).astype("i1")
    return x, key


def dataset(split, omit=""):
    parts = []
    for i, w in enumerate(LATER if split == 2 else EARLY):
        if w.split("_")[1] == omit:
            continue
        sample = np.load(RAW / f"{w}_{split}.npy")
        parts.append((sample, np.full(len(sample), i, "i4")))
    data, wi = map(np.concatenate, zip(*parts, strict=True))
    x, keys = features(data)
    return x, keys, data["y"], wi


def select(labels, window, kind, delay):
    ids = labels[kind].copy()
    ids[labels[kind + "_slack"] < delay] = 0
    assert ids.max(initial=0) < 1 << 28
    return np.where(ids, ids | (window.astype("u4")[:, None] << 28), 0).astype("u4")


def prepare(later):
    RAW.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    exe = RAW / ("labels_later" if later else "labels")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_field_labels.cc",
            "-o",
            exe,
        ],
        check=True,
    )
    examples = read(OUT / ("joint_examples.csv" if later else "examples.csv"))
    cap = max(int(r["rows"]) for r in read(OUT / "sample.csv") if r["split"] == "1")
    records = []
    for i, w in enumerate(LATER if later else EARLY):
        r = next(r for r in examples if r["window"] == w)
        split = int(r["split_ordinal"])
        delay = int(r["child_delay"])
        path = RAW / (w + ".bin")
        args = [
            exe,
            WORK / w,
            STUDY / "raw/m11" / w / "load.bin",
            DATA / (w + ".u8"),
            WORK / (w + ".paired"),
            WINDOWS[w]["period"],
            split,
            FROZEN["horizon"],
            orig,
            ",".join(map(str, LEADS)),
            path,
        ]
        subprocess.run(list(map(str, args)), check=True)
        if path.stat().st_size == 0:
            rows = np.empty(0, ROW)
        else:
            rows = np.memmap(path, ROW, "r")
        assert (rows["ordinal"][1:] >= rows["ordinal"][:-1]).all()
        assert (rows["split"] == (rows["ordinal"] >= split)).all()
        assert (rows["stride"] != 0).all()
        for part in (2,) if later else (0, 1):
            keep = rows["split"] == min(part, 1)
            available = int(keep.sum())
            if part == 0:
                # A positive-only ranking loss. Training sampling may use labels.
                keep &= (rows["y"]["fast_slack"] >= delay).any(axis=1)
            idx = np.flatnonzero(keep)
            rng = np.random.default_rng([SEEDS[0], i, part])
            take = np.sort(rng.choice(idx, min(len(idx), cap), replace=False))
            chosen = rows[take]
            np.save(RAW / f"{w}_{part}.npy", chosen)
            for label in ("fast", "residual"):
                ids = select(chosen["y"], np.full(len(take), i), label, delay)
                row = {
                    "window": w,
                    "part": part,
                    "label": label,
                    "available": available,
                    "sampled": len(take),
                    "eligible": int((ids > 0).any(axis=1).sum()),
                    "multiple": int(((ids > 0).sum(axis=1) > 1).sum()),
                    "union": len(np.unique(ids[ids > 0])),
                }
                for j, d in enumerate(LEADS):
                    row[f"d{d}"] = len(np.unique(ids[ids[:, j] > 0, j]))
                records.append(row)
        print(w, len(rows), records[-1]["union"], flush=True)
    write(RESULT / ("later.csv" if later else "early.csv"), records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--later", action="store_true")
    prepare(cli.parse_args().later)
