"""Bounded reservoir samples with distinct-value future verification."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor

from address_data import CFG, EARLY, RAW, ROOT, WINDOWS, boundary

WORK = RAW / "brain/b"
OUT = ROOT / "measurement/brain/b"
MODELS = OUT / "models"


def build(name):
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c++17",
            "analysis/" + name + ".cc",
            "-o",
            WORK / name,
        ],
        check=True,
    )


def dump(name, rows):
    rows = list(rows)
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def capture(w):
    cut = boundary(w) if w in EARLY else 0
    fields = ["window"] + [
        f"{k}_{s}"
        for s in ["train", "eval"]
        for k in ["total", "sampled", "verified", "gap", "ambiguous"]
    ]
    out = subprocess.check_output(
        [
            WORK / "typed_b_sample",
            w,
            str(WINDOWS[w]["period"]),
            str(cut),
            str(CFG["seed"] + list(WINDOWS).index(w)),
            str(CFG["screen_per_window"] // 2),
        ],
        text=True,
    ).strip()
    print(out, flush=True)
    return dict(zip(fields, out.split(","), strict=True))


if __name__ == "__main__":
    build("typed_b_sample")
    with ThreadPoolExecutor(6) as ex:
        dump("frames", ex.map(capture, WINDOWS))
