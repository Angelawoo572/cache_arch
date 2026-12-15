"""Geometric controls and unique gap-consumer counts before timing."""

import csv
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor

from address_data import LATER, WINDOWS
from discover_data import OUT, WORK, build, dump
from discover_verify import pool
from indicator_data import read

FIELDS = [
    "window",
    "tag",
    "forecasts",
    "linked",
    "exact",
    "gaps",
    "distinct",
    "overlap",
    "gained",
    "lost",
]


def run(w):
    cfg = WINDOWS[w]
    base = [
        row
        for name in ("main", "ablate")
        for row in read(OUT / (name + ".csv"))
        if row["window"] == w
    ]
    cmd = [WORK / "discover_minimum", w, str(cfg["period"]), str(cfg["enable_tick"])]
    tags = [row["tag"] for row in base]
    raw = subprocess.check_output(cmd + tags, text=True)
    rows = list(csv.DictReader(io.StringIO(raw), fieldnames=FIELDS))
    for trial, ref in zip(rows[2:], base, strict=True):
        assert all(trial[k] == ref[k] for k in FIELDS[:6])
    return rows


if __name__ == "__main__":
    build("minimum")
    with ThreadPoolExecutor(5) as executor:
        rows = [r for block in executor.map(run, LATER) for r in block]
    dump("consumers", rows)
    dump("distinct", pool(rows))
    print("PASS")
