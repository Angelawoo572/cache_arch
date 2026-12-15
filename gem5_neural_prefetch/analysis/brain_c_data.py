"""Collect complete 1024-cycle blocks on Fast-only logs, retaining temporal splits."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from address_data import EARLY, FROZEN, LATER, ROOT, WINDOWS, boundary

DATA = ROOT / "raw/brain/c"
OUT = ROOT / "measurement/brain/c"
ROW = np.dtype(
    [
        ("x", "i1", 32),
        *[(n, "<u4") for n in ("i", "clock", "tag", "a", "b")],
        *[(n, "<u2") for n in ("gap", "slackA", "slackB")],
        *[(n, "u1") for n in ("part", "slot", "oldA", "oldB")],
        ("pad", "V2"),
    ]
)
assert ROW.itemsize == 64


def collect(w):
    state = FROZEN["state"]
    args = [
        DATA / "collect",
        ROOT / "raw/m11" / w / "load.bin",
        DATA / f"{w}.bin",
        WINDOWS[w]["period"],
        WINDOWS[w]["enable_tick"],
        boundary(w) if w in EARLY else 0,
        FROZEN["horizon"],
        state["delay"],
        state["shift"],
        16,
    ]
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--split", choices=["early", "late", "all"], default="all")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Isim/np_ext",
            "analysis/brain_c_data.cc",
            "-o",
            DATA / "collect",
        ],
        cwd=ROOT,
        check=True,
    )
    windows = {"all": EARLY + LATER, "early": EARLY, "late": LATER}[args.split]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(collect, windows))
