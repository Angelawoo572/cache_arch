"""Dense event schema shared by M12, including negative observations."""

import argparse
import csv
import gzip
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "measurement/indicator"
RAW = STUDY / "raw/m12"
M11 = STUDY / "measurement/triggers"
HEADER = np.dtype(
    [("tick", "<u8"), ("ordinal", "<u4"), ("commits", "<u4"), ("stream", "<u4"), ("tap", "<u4")]
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fast_metrics(row):
    """Drop legacy overlap counters from the archived issuer's raw output."""
    return {k: v for k, v in row.items() if "d32" not in k.split("_")}


def save(file, rows):
    with (OUT / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def windows():
    return read(M11 / "extraction.csv")


def arrays(w):
    return np.memmap(RAW / w / "anchors.bin", dtype=HEADER, mode="r")


def build(row):
    win = row["window"]
    d = RAW / win
    d.mkdir(exist_ok=True)
    horizon = json.loads((M11 / "design.json").read_text())["horizon"]
    subprocess.run(
        [
            str(RAW / "anchors"),
            str(STUDY / "raw/m11" / win),
            str(d),
            row["period"],
            row["enable_tick"],
            str(horizon),
        ],
        check=True,
    )
    a = arrays(win)
    assert len(a) * 40 == (d / "signals.bin").stat().st_size
    assert len(a) * 8 == (d / "risk.bin").stat().st_size
    assert np.all(a["tick"][1:] >= a["tick"][:-1])
    checks = [r for r in read(M11 / "taps.csv") if r["window"] == win]
    for i, z in enumerate(checks):
        assert np.count_nonzero(a["tap"] == i) == int(z["events"])
    assert np.count_nonzero(a["stream"] == 0) == int(row["fills"]) - int(checks[0]["typed_fills"])
    with (
        gzip.open(STUDY / "raw/m10" / win / "m5out/s10.u64le.gz") as f,
        (d / "occupancy.bin").open("wb") as o,
    ):
        shutil.copyfileobj(f, o)
    print("ready", win, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    arg = p.parse_args()
    with ThreadPoolExecutor(arg.jobs) as pool:
        list(pool.map(build, windows()))
