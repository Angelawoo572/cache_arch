"""Prepare the fixed logged-policy samples for temporal A."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from address_data import EARLY, FROZEN, LATER, WINDOWS
from distance_data import CONTROL, Bank

WORK = Path("raw/plan/a")
OUT = Path("measurement/plan/a")
# Earlier compact operating point, cheap/shallow controls, wider and overlapping alternatives.
BANKS = (Bank(4, 8, 8, 16, 16), Bank(4, 8, 8, 4, 16), Bank(4, 8, 4, 16, 16), CONTROL)
HIST = 8


def save(tag, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(tag):
    with (OUT / (tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def prepare(w):
    d = WORK / w
    d.mkdir(exist_ok=True, parents=True)
    commands = []
    # The logged training stream uses a common lower bound on state visibility.
    delay = 2 + FROZEN["gate"]["decision"]
    for bank in BANKS:
        commands.append(" ".join(map(str, [d / (bank.key + ".bin"), *bank.params(), delay])))
    subprocess.run(
        [
            WORK / "extract",
            w,
            str(FROZEN["state"]["slots"]),
            str(FROZEN["horizon"]),
            "mlp" + str(FROZEN["seed"]) + ".i8",
        ],
        input="\n".join(commands) + "\n",
        text=True,
        check=True,
    )
    print(w, flush=True)


@lru_cache(maxsize=4)
def samples(b, split, omit=None, target="direct"):
    xs = []
    ys = []
    for w in LATER if split == "test" else EARLY:
        if w.split("_")[1] == omit:
            continue
        with np.load(Path("raw/feedback") / w / (split + "_direct.npz")) as f:
            start = int(f["begin"])
            y = f["y"].copy()
        if target != "direct":
            y = np.load(WORK / w / (split + "_" + target + ".npy"))
        xs.append(
            np.fromfile(WORK / w / (b.key + ".bin"), "i1").reshape(-1, HIST + 1, b.bins + 6)[
                start : start + len(y)
            ]
        )
        ys.append(y)
    x = np.concatenate(xs).astype("f") / 127
    y = np.concatenate(ys) @ b.matrix()
    return x, np.column_stack([y, y.sum(1) == 0]).astype("f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Werror",
            "-Wextra",
            "analysis/stream_a_inputs.cc",
            "-o",
            WORK / "extract",
        ],
        check=True,
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(prepare, WINDOWS))
