"""Recover frozen requests and P/F projections for the issuer replay on Sacramento."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from frozen_indicator import (
    CACHE,
    RAW,
    SOURCE,
    STUDY,
    check_streams,
    inputs,
    load,
    verify,
)

WORK = RAW / "feedback"
REPORT = STUDY / "measurement/feedback"
FIELDS = (
    "selected",
    "accepted",
    "reserved",
    "commits",
    "returns",
    "fills",
    "admitted_edges",
    "selected_edges",
    "gaps",
)


def extract(row, *, key, gate):
    w = row["window"]
    src = inputs(w)
    for name in ("anchors.bin", "issuer.bin"):
        verify(src[name], row["input_sha256"][name])
    check_streams(row, CACHE / key)
    d = WORK / w
    d.mkdir(exist_ok=True)
    args = [
        WORK / "booking_extract",
        RAW / "m11" / w,
        RAW / "m12" / w,
        CACHE / key / w,
        RAW / "address" / w,
        d,
        row["period"],
        row["enable_tick"],
        gate["decision"],
        gate["widths"][2],
        gate["launch_ii"],
        gate["queue"],
    ]
    line = subprocess.check_output(list(map(str, args)), text=True)
    values = dict(zip(FIELDS, map(int, line.split(",")), strict=True))
    for name in ("selected", "accepted", "reserved"):
        assert values[name] == row["counts"][name]
    print(w, values["accepted"], "admitted requests verified", flush=True)
    return {"window": w, **values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    params, key = load()
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            SOURCE / "booking_extract.cc",
            "-o",
            WORK / "booking_extract",
        ],
        check=True,
    )
    run = partial(extract, key=key, gate=params["gate"])
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, params["windows"]))
    with (REPORT / "extract.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
