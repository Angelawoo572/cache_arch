"""Window splits, binaries and common file formats for the joint plan study."""

import argparse
import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from address_data import EARLY, FROZEN, LATER, ROOT, SEEDS, WINDOWS

__all__ = [
    "EARLY",
    "FROZEN",
    "LATER",
    "OFFER",
    "OUT",
    "RAW",
    "REPLY",
    "ROOT",
    "SEEDS",
    "STEPS",
    "WINDOWS",
    "compile_source",
    "prepare",
    "read",
    "write",
]

OUT = ROOT / "measurement/plan"
RAW = ROOT / "raw/plan"
STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128]
OFFER = np.dtype(
    [
        ("pc", "<u8"),
        ("va", "<u8"),
        ("at", "<u4"),
        ("service", "<u4"),
        ("x", "i1", 24),
        ("stride", "<i2"),
        ("offset", "<i2"),
        ("ordinal", "<u4"),
    ]
)
REPLY = np.dtype([("target", "<u8"), ("id", "<u4"), ("due", "<u4")])


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    rows = list(rows)
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compile_source(key, *extra):
    RAW.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            *extra,
            "analysis/" + key + ".cc",
            "-o",
            RAW / key,
        ],
        check=True,
    )


def prepare(tags, n, early=False):
    compile_source("plan_trace")
    programs = json.loads((ROOT / "sim/workloads.json").read_text())

    def generate(w):
        p = WINDOWS[w]
        g = programs[w.split("__")[0]]["args"].split()
        graph = ROOT.parent / g[g.index("-f") + 1]
        command = [
            RAW / "plan_trace",
            w,
            p["period"],
            p["enable_tick"],
            FROZEN["horizon"],
            graph,
            "initial" if "counter" in tags else "reuse",
            FROZEN["state"]["delay"],
            *tags,
        ]
        s = subprocess.run(list(map(str, command)), text=True, capture_output=True, check=False)
        if s.returncode:
            raise RuntimeError((w, s.returncode, s.stderr[-1500:]))
        print(s.stdout.splitlines()[0], flush=True)
        return list(
            csv.DictReader(
                io.StringIO(s.stdout),
                fieldnames=[
                    "window",
                    "tag",
                    "images",
                    "verified",
                    "gaps",
                    "triggers",
                    "candidates",
                    "readable",
                    "exact_lines",
                ],
            )
        )

    with ThreadPoolExecutor(n) as pool:
        res = [r for part in pool.map(generate, EARLY if early else EARLY + LATER) for r in part]
    write("images_" + tags[0], res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--early", action="store_true")
    a = ap.parse_args()
    prepare(a.tags, a.jobs, a.early)
