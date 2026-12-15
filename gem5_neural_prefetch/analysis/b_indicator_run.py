"""Score B on producer commit with the common frozen readout. No future labels."""

import argparse
import csv
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor

from address_data import EARLY, LATER, SEEDS, WINDOWS
from frozen_indicator import BUNDLE, CACHE, RAW, STUDY, digest, load, verify

ROOT = RAW / "plan"
OUT = STUDY / "measurement/routing/c"
PARAMS, KEY = load()


def tags(w):
    group = ["query", "joint", "blind"]
    return (
        [f"{tag}_{seed}" for seed in SEEDS for tag in group]
        + ["minimum"]
        + ([f"qomit_{seed}" for seed in SEEDS] if w in LATER else [])
    )


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(w):
    win = WINDOWS[w]
    state = PARAMS["state"]
    assert state["slots"] == 32 and state["fifo"] == 8
    ref = CACHE / KEY / w / "scores.u8"
    verify(ref, win["output_sha256"]["scores.u8"])
    cmd = [
        ROOT / "b_indicator",
        w,
        win["period"],
        state["shift"],
        state["delay"],
        ref,
        BUNDLE / "weights.txt",
        *tags(w),
    ]
    out = subprocess.run(list(map(str, cmd)), text=True, capture_output=True, check=False)
    if out.returncode:
        raise RuntimeError((w, out.stderr))
    result = list(
        csv.DictReader(
            io.StringIO(out.stdout),
            fieldnames=["window", "tag", "verified", "commits", "drops", "edges"],
        )
    )
    assert [r["tag"] for r in result] == tags(w)
    for row in result:
        path = ROOT / w / ("ind_" + row["tag"] + ".bin")
        assert path.stat().st_size == 2 * int(row["edges"])
        row["sha256"] = digest(path)
    print(w, "verified", result[0]["verified"], flush=True)
    return result


def main(jobs):
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/b_indicator.cc",
            "-o",
            ROOT / "b_indicator",
        ],
        check=True,
    )
    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for group in pool.map(score, EARLY + LATER) for r in group]
    write("parity", rows)
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    main(parser.parse_args().jobs)
