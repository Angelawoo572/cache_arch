"""Assign one unit of credit across all timely anchors per demand."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from indicator_data import OUT, RAW, STUDY, read, save, windows

KEYS = (
    "events",
    "pairs128",
    "pairsObs",
    "shared128",
    "sharedObs",
    "distinct128",
    "distinctObs",
    "sum128",
    "sumObs",
)


def run(row):
    win = row["window"]
    path = RAW / win
    src = STUDY / "raw/m11"
    result = subprocess.check_output(
        [str(RAW / "credit"), str(src / win), str(path), row["period"], str(src / "options.txt")],
        text=True,
    )
    stats = dict(zip(KEYS, result.strip().split(","), strict=True))
    original = next(r for r in read(OUT / "labels.csv") if r["window"] == win and r["tap"] == "all")
    assert stats["events"] == original["events"]
    assert stats["pairs128"] == original["contributions128"]
    ids = np.fromfile(path / "sample.bin", dtype="<u4")
    tmp = path / "sample_credit.part"
    y = np.fromfile(tmp, dtype="<f4").reshape(-1, 2)
    assert len(y) == len(ids)
    labels = np.memmap(path / "labels.bin", mode="r", dtype="<u4").reshape(-1, 8)[ids]
    for j, suffix in enumerate(("128", "Obs")):
        total = round(float(stats["sum" + suffix]))
        assert total == int(stats["distinct" + suffix])
        assert int(original["whole" + suffix]) <= total
        assert np.array_equal(y[:, j] > 0, labels[:, j + 1] > 0)
        assert np.all(y[:, j] <= labels[:, j + 1])
    tmp.replace(path / "sample_credit.bin")
    stats["sample"] = len(ids)
    print("credit", win, stats["distinct128"], stats["distinctObs"], flush=True)
    return dict(window=win, **stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        save("credit.csv", list(pool.map(run, windows())))
