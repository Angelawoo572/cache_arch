"""Vary publication delay without changing the FIFO capacity or sample positions."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import neural_history
from indicator_data import RAW, windows
from neural_data import CFG, write


def replay(task):
    row, profile = task
    w = row["window"]
    stats = subprocess.check_output(
        [str(RAW / "state"), str(RAW / w), row["period"], *map(str, profile), "0"], text=True
    )
    fields = [
        "tag",
        "slots",
        "shift",
        "delay",
        "fifo",
        "events",
        "hits",
        "evictions",
        "dropped",
        "peak",
    ]
    info = dict(
        window=w, **dict(zip(fields, [*profile, *map(int, stats.strip().split(","))], strict=True))
    )
    return neural_history.run((row, profile[0], info))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    neural_history.STATE.extend(CFG["updates"])
    with ThreadPoolExecutor(p.parse_args().jobs) as pool:
        write(
            "update.csv",
            list(pool.map(replay, [(r, g) for g in CFG["updates"] for r in windows()])),
        )
