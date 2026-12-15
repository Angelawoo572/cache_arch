"""Build marginal lead-time labels with an early-locked reference clock per bank."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from address_data import EARLY, FROZEN, LATER
from rebook import args
from stream_a_data import BANKS
from stream_a_data import read as previous
from stream_a_diagnostics import unpack
from stream_a_fit import data

WORK = Path("raw/routing/a")
OUT = Path("measurement/routing/a")
WINDOWS = EARLY + LATER
PROFILES = ("compact", "selected")


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


@cache
def references():
    return [unpack(previous(name)[0])[0] for name in PROFILES]


def path(w, b):
    return WORK / f"{w}_{b}.u32"


def prepare(w):
    cmds = []
    for ref in references():
        timing = ref.cost()
        cmds.append(
            " ".join(
                map(
                    str,
                    [
                        path(w, ref.bank),
                        "mlp" + str(FROZEN["seed"]) + ".i8",
                        *ref.z.params(),
                        FROZEN["state"]["slots"],
                        FROZEN["horizon"],
                        timing["latency"],
                        timing["ii"],
                        FROZEN["gate"]["query_ii"],
                    ],
                )
            )
        )
    subprocess.run(
        [WORK / "targets", *map(str, args(w))], input="\n".join(cmds) + "\n", text=True, check=True
    )
    results = []
    for ref in references():
        for split in ("train", "dev") if w in EARLY else ("test",):
            x = labels(w, ref.bank, split)
            assert (x[:, :, 2:] <= x[:, :, 1:2]).all() and (x[:, :, 1] <= x[:, :, 0]).all()
            results.append(
                {
                    "bank": ref.bank,
                    "window": w,
                    "split": split,
                    "events": len(x),
                    "exact": int((x[:, :, 0].sum(1) > 0).sum()),
                    "timely": int((x[:, :, 1].sum(1) > 0).sum()),
                    "onset": int((x[:, :, 2].sum(1) > 0).sum()),
                    "loose": int((x[:, :, 3].sum(1) > 0).sum()),
                }
            )
    print(w, flush=True)
    return results


@lru_cache(maxsize=64)
def labels(w, b, split):
    with np.load("raw/feedback/" + w + "/" + split + "_direct.npz") as f:
        lo = int(f["begin"])
        n = len(f["ids"])
    x = np.fromfile(path(w, b), "<u4").reshape(-1, BANKS[b].bins, 4)
    return x[lo : lo + n].astype("f")


@lru_cache(maxsize=6)
def outcomes(bank, split, omit=None):
    return np.concatenate(
        [
            labels(w, bank, split)
            for w in (LATER if split == "test" else EARLY)
            if w.split("_")[1] != omit
        ]
    )


def examples(a, split, omit=None):
    x, h, old = data(a, split, omit)
    target = outcomes(a.bank, split, omit)
    assert len(x) == len(target)
    return x, h, old, target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    cfg = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    for target, source in [("targets", "lead_a_targets"), ("driver", "stream_a_replay")]:
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-march=native",
                "analysis/" + source + ".cc",
                "-o",
                WORK / target,
            ],
            check=True,
        )
    with ThreadPoolExecutor(cfg.jobs) as pool:
        save("labels", [r for batch in pool.map(prepare, WINDOWS) for r in batch])
