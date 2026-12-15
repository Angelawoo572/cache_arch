"""Reachable line targets under the frozen gate and reference feedback policy."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from address_data import EARLY, FROZEN
from distance_data import CONTROL, Bank
from rebook import WORK as LOG
from rebook import args

OUT = Path("measurement/brain/a")
WORK = Path("raw/brain/a")
BANKS = {w: Bank(CONTROL.bins, w, w, CONTROL.depth, CONTROL.decay) for w in (2, 4, 8)}


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def build(src, output):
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
            "-I",
            "sim/np_ext",
            "analysis/" + src + ".cc",
            "-o",
            WORK / output,
        ],
        check=True,
    )


def timing(bank, degree, context=True):
    # As in the spatial control, schedule one 8-input dot per group and cycle.
    # The first winner costs three stages after those issues. Pipeline one
    # more masked reduction stage for each additional rank.
    groups = FROZEN["lanes"] // 8
    ii = (bank.bins + int(context) + groups - 1) // groups
    return ii + 3 + degree - 1, ii


def prepare(w):
    cmds = []
    for bank in BANKS.values():
        delay, ii = timing(bank, 1)
        cmds.append(
            " ".join(
                map(
                    str,
                    [
                        WORK / (w + "_" + bank.key + ".u32"),
                        "mlp" + str(FROZEN["seed"]) + ".i8",
                        *bank.params(),
                        FROZEN["state"]["slots"],
                        FROZEN["horizon"],
                        delay,
                        ii,
                        FROZEN["gate"]["query_ii"],
                    ],
                )
            )
        )
    subprocess.run(
        [WORK / "targets", *map(str, args(w))], input="\n".join(cmds) + "\n", text=True, check=True
    )
    print(w, flush=True)


@lru_cache(maxsize=6)
def logged(width, split):
    bank = BANKS[width]
    xx, yy, groups = [], [], []
    for w in EARLY:
        d = LOG / w
        with np.load(d / (split + "_direct.npz")) as f:
            lo = int(f["begin"])
            hi = lo + len(f["ids"])
        x = np.fromfile(d / (bank.key + ".x"), "i1").reshape(-1, bank.bins + 3)[lo:hi]
        y = np.fromfile(WORK / (w + "_" + bank.key + ".u32"), "<u4").reshape(-1, bank.bins, 4)[
            lo:hi
        ]
        assert len(x) == len(y) == hi - lo and (y[:, :, 1] <= y[:, :, 0]).all()
        xx.append(x)
        yy.append(y[:, :, 1:3])
        groups.extend([w.split("_")[1]] * len(x))
    return np.concatenate(xx).astype("f"), np.concatenate(yy).astype("f"), np.array(groups)


def examples(width, split, omit):
    x, y, g = logged(width, split)
    if omit == "full":
        return x, y
    return x[g != omit], y[g != omit]


if __name__ == "__main__":
    build("lead_a_targets", "targets")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(prepare, EARLY))
