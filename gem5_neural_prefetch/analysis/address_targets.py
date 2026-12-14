"""Extract supervised commit targets against the frozen schedule on Sacramento."""

import argparse
import csv
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from frozen_indicator import (
    CACHE,
    RAW,
    SOURCE,
    STUDY,
    check_streams,
    inputs,
    load,
    verify,
)

WORK = RAW / "address"
REPORT = STUDY / "measurement/address"
MODEL = STUDY / "measurement/neural/flat/windows.csv"


def reference(params):
    with MODEL.open() as f:
        return {
            (r["window"], r["service"], r["choice"]): r
            for r in csv.DictReader(f)
            if r["gate"] == params["name"]
            and int(r["seed"]) == params["seed"]
            and r["policy"] == "and"
            and r["timing"] == "hardware"
        }


def extract(row, *, ref, key, width):
    win = row["window"]
    verify(inputs(win)["anchors.bin"], row["input_sha256"]["anchors.bin"])
    check_streams(row, CACHE / key)
    folder = WORK / win
    folder.mkdir(exist_ok=True)
    args = [
        WORK / "targets",
        RAW / "m11" / win,
        RAW / "m12" / win,
        CACHE / key / win,
        folder,
        row["period"],
        row["enable_tick"],
        width,
    ]
    report = subprocess.check_output(list(map(str, args)), text=True)
    results = []
    sizes = {n: (folder / (n + ".bin")).stat().st_size // 16 for n in ("rows", "edges", "gaps")}
    for r in csv.DictReader(io.StringIO(report)):
        if not win.endswith("__o0"):
            old = ref[win, r["service"], r["choice"]]
            for field, value in r.items():
                if field in old and value != old[field]:
                    raise ValueError((win, field, value, old[field]))
            assert int(old["accepted_C"]) == sizes["rows"] and int(old["gaps"]) == sizes["gaps"]
        results.append(dict(window=win, **sizes, **r))
    print(win, sizes, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    params, key = load()
    WORK.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(SOURCE / "address_targets.cc"),
            "-o",
            str(WORK / "targets"),
        ],
        check=True,
    )
    run = partial(extract, ref=reference(params), key=key, width=params["gate"]["widths"][2])
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for batch in pool.map(run, params["windows"]) for r in batch]
    with (REPORT / "targets.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified later whole-load and fragment counts at both service assumptions.")


if __name__ == "__main__":
    main()
