"""Run bounded link discovery on committed loads with no PC allowlist."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor

from address_data import CFG, EARLY, RAW, ROOT, WINDOWS, boundary

WORK = RAW / "plan"
OUT = ROOT / "measurement/plan/b"


def build(name):
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-march=native",
            f"analysis/discover_{name}.cc",
            "-o",
            WORK / ("discover_" + name),
        ],
        check=True,
    )


def run(w):
    (WORK / w).mkdir(exist_ok=True)
    p = WINDOWS[w]
    subprocess.run(
        [WORK / "discover_counter", w, str(p["period"]), str(p["enable_tick"])], check=True
    )


def dump(name, rows):
    rows = list(rows)
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def capture(w):
    (WORK / w).mkdir(exist_ok=True)
    p = WINDOWS[w]
    cut = boundary(w) if w in EARLY else 0
    fields = [
        "window",
        "train",
        "positive_train",
        "ambiguous_train",
        "eval",
        "positive_eval",
        "ambiguous_eval",
    ]
    output = subprocess.check_output(
        [
            WORK / "discover_sample",
            w,
            str(p["period"]),
            str(p["enable_tick"]),
            str(cut),
            str(CFG["seed"] + list(WINDOWS).index(w)),
        ],
        text=True,
    )
    print(output.strip(), flush=True)
    return dict(zip(fields, output.strip().split(","), strict=True))


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(6) as pool:
        if "--sample-only" not in sys.argv:
            build("counter")
            list(pool.map(run, WINDOWS))
        build("sample")
        dump("census", pool.map(capture, WINDOWS))
