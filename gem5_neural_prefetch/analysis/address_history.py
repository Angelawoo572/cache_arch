"""Bounded direct-address history. Read only contemporary events and gate marks.

Every int16 scalar has a named scale. Sequence rows are the published suffix,
oldest first, with zero padding on the left. Log times are floor(log2(1+t))
after clipping cycles to 4095. Line and byte differences saturate at ±127.
The metadata carries actual PCs for audit and non-neural table indexing only.
"""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from frozen_indicator import CACHE, RAW, STUDY, inputs, load, verify

WORK = RAW / "address"
REPORT = STUDY / "measurement/address"
GROUPS = {
    "address": [
        "width",
        "byte_offset",
        "line_offset",
        "history",
        "delta",
        "prior_delta",
        "acceleration",
        "run",
        "page_cross",
        "byte_delta",
    ],
    "timing": ["age", "interval", "service", "event_service", "gap_age"],
    "fast": [
        "current_gap",
        "current_late",
        "current_stride",
        "current_spp",
        "previous_gap",
        "recent_gaps",
        "older_gaps",
        "late",
        "stride_timely",
        "spp_timely",
    ],
    "value": ["value_low", "value_bits", "value_delta", "value_line_delta"],
    "cross": ["cross_valid", "cross_delta", "cross_step", "cross_gap", "cross_age", "cross_value"],
    "relation": [
        "relations",
        "form",
        "producer_valid",
        "producer_age",
        "producer_low",
        "producer_bits",
        "producer_delta",
    ],
}
NAMES = [k for group in GROUPS.values() for k in group]
SEQ = ("valid", "delta", "interval", "service", "gap", "late", "stride", "spp")
SCALE = np.array(
    [8, 63, 63, 16, 127, 127, 254, 15, 1, 127]
    + [12] * 5
    + [1, 1, 1, 1, 1, 8, 8, 16, 16, 16]
    + [255, 64, 127, 127]
    + [1, 127, 127, 1, 12, 255]
    + [16, 12, 1, 12, 255, 64, 127],
    dtype=np.float32,
)
SEQ_SCALE = np.array([1, 127, 12, 12, 1, 1, 1, 1], dtype=np.float32)
META = np.dtype([(k, "<u8") for k in ("event", "tick", "pc", "line")])
COUNTS = [
    "events",
    "commits",
    "publications",
    "fifo_drops",
    "collisions",
    "returns",
    "return_conflicts",
    "rows",
    "warm",
    "linked",
]
assert len(NAMES) == len(SCALE) == 42


def state_bits(names, history=0):
    """Increment beyond the gate and shared relation detector. Logical bits only."""
    names = set(names)
    state = load()[0]["state"]
    slots, fifo = state["slots"], state["fifo"]
    # Reuse indicator masks and history length. Store steps and two log times.
    total = slots * history * (8 + 4 + 4)
    if "byte_delta" in names:
        total += (slots + fifo) * 6
    if names.intersection({"value_delta", "value_line_delta"}):
        total += (slots + fifo) * 64
    if names.intersection(GROUPS["cross"]):
        # Two recent distinct PCs, line, time, step, low value, gap and valid.
        total += 2 * (64 + 58 + 32 + 8 + 8 + 1 + 1)
        if not names.intersection({"value_delta", "value_line_delta"}):
            total += fifo * 8
    if names.intersection(GROUPS["relation"][2:]):
        # One tag per linked consumer plus a single pending write.
        total += (slots + 1) * (64 + 32 + 8 + 7 + 8 + 1)
    return total


def read_history(window):
    """Return event metadata, raw scalar matrix and raw temporal matrix in index order."""
    folder = WORK / window
    meta = np.memmap(folder / "history_meta.bin", dtype=META, mode="r")
    x = np.memmap(folder / "features.bin", dtype="<i2", mode="r").reshape(len(meta), len(NAMES))
    seq = np.memmap(folder / "sequence.bin", dtype="i1", mode="r").reshape(len(meta), 16, len(SEQ))
    return meta, x, seq


def extract(row, key, state):
    win = row["window"]
    dest = WORK / win
    dest.mkdir(exist_ok=True)
    for name in ["anchors.bin", "signals.bin"]:
        verify(inputs(win)[name], row["input_sha256"][name])
    gate = CACHE / key / win / "gate.u8"
    verify(gate, row["output_sha256"]["gate.u8"])
    args = [WORK / "address_history", RAW / "m12" / win, gate, row["period"]]
    args.extend(state[k] for k in ("slots", "shift", "delay", "fifo"))
    counts = subprocess.check_output([*map(str, args), str(dest)], text=True)
    result = dict(zip(COUNTS, map(int, counts.strip().split(",")), strict=True))
    m, x, h = read_history(win)
    anchors = np.memmap(inputs(win)["anchors.bin"], dtype="<u4", mode="r").reshape(-1, 6)
    ids = np.flatnonzero((np.fromfile(gate, "u1") == 7) & (anchors[:, 5] == 0))
    assert np.array_equal(ids, m["event"])
    assert len(m) == result["rows"]
    assert np.array_equal(h[:, :, 0].sum(axis=1), x[:, NAMES.index("history")])
    assert np.array_equal(h[:, -1, 1], x[:, NAMES.index("prior_delta")])
    assert np.all(np.max(np.abs(x), axis=0) <= SCALE)
    assert np.all(np.max(np.abs(h), axis=(0, 1)) <= SEQ_SCALE)
    print(win, len(m), "commit rows verified", flush=True)
    return dict(window=win, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    cfg, key = load()
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            str(STUDY / "analysis/address_history.cc"),
            "-o",
            str(WORK / "address_history"),
        ],
        check=True,
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(partial(extract, key=key, state=cfg["state"]), cfg["windows"]))
    with (REPORT / "history.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
