"""Replay the frozen 21 x 4 x 2 network, optionally enabling its extra output."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from address_data import DATA, FROZEN, KEY, ROW, WINDOWS
from frozen_indicator import BUNDLE, CACHE, RAW, STUDY, digest, inputs, verify

WORK = RAW / "feedback"
REPORT = STUDY / "measurement/feedback"


def write(name, rows):
    REPORT.mkdir(exist_ok=True, parents=True)
    with (REPORT / f"third_{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(w, heads):
    row = WINDOWS[w]
    d = WORK / w
    d.mkdir(exist_ok=True, parents=True)
    g = CACHE / KEY / w
    for name, path in inputs(w).items():
        verify(path, row["input_sha256"][name])
    for name in ("scores.u8", "gate.u8"):
        verify(g / name, row["output_sha256"][name])
    s = FROZEN["state"]
    args = [
        WORK / "third_output",
        RAW / "m12" / w,
        row["period"],
        s["slots"],
        s["shift"],
        s["delay"],
        s["fifo"],
        d,
        BUNDLE / "weights.txt",
        g / "gate.u8",
        heads,
    ]
    n, c = map(int, subprocess.check_output([str(x) for x in args], text=True).split())
    gate = np.fromfile(g / "gate.u8", "u1")
    tap = np.memmap(RAW / "m12" / w / "anchors.bin", dtype="<u4", mode="r").reshape(-1, 6)[:, 5]
    ids = np.fromfile(DATA / w / "rows.bin", ROW)["event"]
    assert n == len(gate) and np.array_equal(np.flatnonzero((tap == 0) & (gate == 7)), ids)
    assert len(ids) == c and (d / "hidden.u8").stat().st_size == 4 * c
    scores = d / "recomputed.u8"
    verify(scores, row["output_sha256"]["scores.u8"])
    assert scores.read_bytes() == (g / "scores.u8").read_bytes()
    result = {
        "window": w,
        "all_events": n,
        "admitted_c": c,
        "byte_count": 2 * n,
        "mismatches": 0,
        "score_sha256": digest(scores),
        "hidden_sha256": digest(d / "hidden.u8"),
    }
    if heads != "-":
        for line in Path(heads).read_text().splitlines():
            seed = line.split()[0]
            extra = d / f"confidence_{seed}.u8"
            verify(extra, digest(d / f"projection_{seed}.u8"))
    print(w, n, c, flush=True)
    return result


def extract(jobs, verify_heads):
    WORK.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/third_output.cc",
            "-o",
            WORK / "third_output",
        ],
        check=True,
    )
    heads = REPORT / "third_weights.txt" if verify_heads else "-"
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(partial(run, heads=heads), WINDOWS))
    write("audit" if verify_heads else "hidden", rows)
    print("matched", sum(r["byte_count"] for r in rows), "frozen score bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--verify-heads", action="store_true")
    a = p.parse_args()
    extract(a.jobs, a.verify_heads)
