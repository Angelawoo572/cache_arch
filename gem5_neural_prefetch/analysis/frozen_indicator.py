"""Reproduce the historical gate from its measured selection without fitting it again."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parent
STUDY = SOURCE.parent
BUNDLE = STUDY / "measurement/neural/frozen"
RAW = STUDY / "raw"
CACHE = RAW / "neural" / "frozen"
SOURCES = (
    "trigger_common.hh",
    "indicator_state.cc",
    "neural_history.cc",
    "neural_infer.cc",
    "indicator_replay.cc",
    "neural_issuer.cc",
    "frozen_schedule.cc",
)
COUNTS = ("events", "eligible", "queries", "selected", "accepted", "reserved")
FILES = ("scores.u8", "gate.u8", "slots.bin")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Content differs from the frozen indicator: {path}")


def historical():
    """Recover the original replay inputs from the calibration results and stream audit."""
    from flat_freeze import DATA, parameters

    data, _ = parameters()
    data["windows"] = []
    with (DATA / "stream_audit.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["window"]
            data["windows"].append(
                {
                    "window": name,
                    "period": int(row["period"]),
                    "enable_tick": int(row["enable_tick"]),
                    "input_sha256": {k: row[k] for k in inputs(name)},
                    "output_sha256": {k: row[k] for k in FILES},
                    "counts": {k: int(row[k]) for k in COUNTS},
                }
            )
    key = json.loads((STUDY / "measurement/address/predictor.json").read_text())["gate"]
    encoded = (json.dumps(data, indent=2) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != key:
        raise ValueError("The replay settings or stream fingerprints differ from the address study")
    return data, key


def load(path=BUNDLE):
    if path == BUNDLE:
        data, key = historical()
    else:
        manifest = path / "indicator.json"
        key = (path / "indicator.sha256").read_text().split()[0]
        verify(manifest, key)
        data = json.loads(manifest.read_text())
    verify(path / "weights.txt", data["weights_sha256"])
    for filename, checksum in data["source_sha256"].items():
        verify(SOURCE / filename, checksum)
    return data, key


def inputs(win):
    d = RAW / "m12" / win
    return {
        **{k: d / k for k in ("anchors.bin", "signals.bin", "occupancy.bin")},
        "issuer.bin": RAW / "m11" / win / "issuer.bin",
    }


def compile_runtime(build):
    for unit in ("neural_infer", "frozen_schedule"):
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-march=native",
                str(SOURCE / (unit + ".cc")),
                "-o",
                str(build / unit),
            ],
            check=True,
            env={**os.environ, "TMPDIR": str(build)},
        )


def reserve(binary, params, row, score_file, out):
    gate = params["gate"]
    args = [
        RAW / "m12" / row["window"],
        RAW / "m11" / row["window"],
        row["period"],
        row["enable_tick"],
        score_file,
        gate["utility"],
        gate["risk"],
        gate["decision"],
        gate["query_ii"],
        gate["widths"][2],
        gate["launch_ii"],
        gate["queue"],
        out,
    ]
    line = subprocess.check_output([str(binary), *map(str, args)], text=True)
    return dict(zip(COUNTS, map(int, line.strip().split(",")), strict=True))


def check_streams(row, dest):
    d = dest / row["window"]
    for file in FILES:
        verify(d / file, row["output_sha256"][file])


def regenerate(row, params, build, dest):
    win = row["window"]
    for name, path in inputs(win).items():
        verify(path, row["input_sha256"][name])
    out = dest / win
    out.mkdir()
    state = params["state"]
    args = [
        RAW / "m12" / win,
        row["period"],
        state["slots"],
        state["shift"],
        state["delay"],
        state["fifo"],
        out,
        "scores=" + str(BUNDLE / "weights.txt"),
    ]
    subprocess.run([str(build / "neural_infer"), *map(str, args)], check=True)
    counts = reserve(build / "frozen_schedule", params, row, out / "scores.u8", out)
    if counts != row["counts"]:
        raise ValueError(f"Admission mismatch in {win}")
    check_streams(row, dest)
    print("verified", win, counts["accepted"], "launches", flush=True)


def replay(params, key, jobs):
    CACHE.mkdir(exist_ok=True, parents=True)
    target = CACHE / key
    with TemporaryDirectory(dir=CACHE) as temp:
        build = Path(temp)
        compile_runtime(build)
        dest = build / "streams"
        dest.mkdir()
        with ThreadPoolExecutor(jobs) as pool:
            list(
                pool.map(
                    partial(regenerate, params=params, build=build, dest=dest), params["windows"]
                )
            )
        if target.exists():
            # A rerun checks both copies. Never overwrite an earlier schedule.
            for row in params["windows"]:
                check_streams(row, target)
        else:
            dest.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay",
        action="store_true",
        help="Rebuild integer scores and slot assignments from the recorded Fast inputs on Sacramento",
    )
    mode.add_argument(
        "--check-streams",
        action="store_true",
        help="Verify the existing schedules on Sacramento without running inference",
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    params, key = load()
    gate = params["gate"]
    print("Verified", key)
    print(
        params["name"],
        params["shape"],
        "seed",
        params["seed"],
        "utility >=",
        gate["utility"],
        "AND risk >=",
        gate["risk"],
    )
    print(
        "Decision cycles",
        gate["decision"],
        "query spacing",
        gate["query_ii"],
        "C/P/F widths",
        gate["widths"],
    )
    if args.replay:
        print(replay(params, key, args.jobs))
    elif args.check_streams:
        for row in params["windows"]:
            verify(inputs(row["window"])["anchors.bin"], row["input_sha256"]["anchors.bin"])
            check_streams(row, CACHE / key)
        print(
            "Verified all event positions, score bytes, admissions and slot times at", CACHE / key
        )
    else:
        print(
            "Bundle and runtime sources match. Use --replay on Sacramento to check the full traces."
        )


if __name__ == "__main__":
    main()
