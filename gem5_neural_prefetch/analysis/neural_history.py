"""Replay ordered history on the exact sample positions used by the scalar baselines."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from indicator_data import OUT, RAW, STUDY, read, windows

WORK = STUDY / "raw/neural"
RESULTS = STUDY / "measurement/neural"
STATE = json.loads((OUT / "design.json").read_text())["state"]


def command(row, tag, mode="both"):
    profile = next(p for p in STATE if p[0] == tag)
    return [
        str(WORK / "history"),
        str(RAW / row["window"]),
        row["period"],
        *map(str, profile[1:]),
        mode,
    ]


def run(task):
    row, tag, before = task
    w = row["window"]
    dest = WORK / w / ("seq" + tag + ".bin")
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".part")
    result = subprocess.check_output([*command(row, tag, "sample"), tag, str(tmp)], text=True)
    fields = ("events", "hits", "evictions", "dropped", "peak", "checked", "cold", "full", "valid")
    info = dict(zip(fields, map(int, result.strip().split(","))))
    assert all(int(before[k]) == info[k] for k in fields[:5])
    assert tmp.stat().st_size == info["checked"] * 128
    tmp.replace(dest)
    print(tag, w, info["checked"], flush=True)
    return {**before, **info}


def verify(row):
    """Check each dense scalar vector and every sampled sequence without writing a dense file."""
    w = row["window"]
    src = RAW / w
    ids = np.fromfile(src / "sample.bin", "<u4")
    scalar = np.memmap(src / "x32.bin", mode="r", dtype="<u2").reshape(-1, 32)
    seq = np.fromfile(WORK / w / "seq32.bin", "u1").reshape(-1, 16, 8)
    flags = (seq[:, :, :5] << np.arange(5, dtype="u1")).sum(axis=2, dtype="u1")
    packed = np.concatenate([flags[:, :, None], seq[:, :, 5:]], axis=2).reshape(-1, 64)
    with subprocess.Popen(command(row, "32"), stdout=subprocess.PIPE) as proc:
        for first in range(0, len(scalar), 32768):
            last = min(first + 32768, len(scalar))
            data = proc.stdout.read((last - first) * 128)
            chunk = np.frombuffer(data, "u1").reshape(last - first, 128)
            assert np.array_equal(chunk[:, :64].view("<u2"), scalar[first:last])
            left, right = np.searchsorted(ids, [first, last])
            assert np.array_equal(chunk[ids[left:right] - first, 64:], packed[left:right])
        assert not proc.stdout.read(1) and proc.wait() == 0
    print("verified", w, len(scalar), len(ids), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--verify-dense", action="store_true")
    args = parser.parse_args()
    results = []
    reference = {(r["window"], r["tag"]): r for r in read(OUT / "state.csv")}
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.verify_dense:
            list(pool.map(verify, windows()))
            return
        for tag, *_ in STATE:
            jobs = [(r, tag, reference[r["window"], tag]) for r in windows()]
            results.extend(pool.map(run, jobs))
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "history.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
