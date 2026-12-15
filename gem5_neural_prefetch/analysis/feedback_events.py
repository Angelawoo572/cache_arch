"""Publish completed gap evidence and all tap query clocks in the issuer time base."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from frozen_indicator import CACHE, RAW, SOURCE, STUDY, inputs, load, verify

WORK = RAW / "feedback"
REPORT = STUDY / "measurement/feedback"
FIELDS = (
    "gaps",
    "updates",
    "invalid_issue",
    "before_base",
    "unknown_service",
    "both_lines",
    "second_only",
    "queries",
)


def extract(row, *, key, delay, ii):
    w = row["window"]
    gate = CACHE / key / w / "gate.u8"
    anchors = inputs(w)["anchors.bin"]
    verify(gate, row["output_sha256"]["gate.u8"])
    verify(anchors, row["input_sha256"]["anchors.bin"])
    d = WORK / w
    d.mkdir(exist_ok=True)
    args = [
        WORK / "feedback_events",
        RAW / "m11" / w,
        anchors,
        gate,
        d,
        row["period"],
        row["enable_tick"],
        delay,
        ii,
    ]
    line = subprocess.check_output(list(map(str, args)), text=True)
    values = dict(zip(FIELDS, map(int, line.split(",")), strict=True))
    assert values["queries"] == row["counts"]["queries"]
    assert values["gaps"] * 16 == (RAW / "address" / w / "gaps.bin").stat().st_size
    print(w, values["updates"], "published updates", flush=True)
    return {"window": w, **values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6)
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
            SOURCE / "feedback_events.cc",
            "-o",
            WORK / "feedback_events",
        ],
        check=True,
    )
    run = partial(extract, key=key, delay=params["state"]["delay"], ii=params["gate"]["query_ii"])
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, params["windows"]))
    with (REPORT / "feedback_events.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
