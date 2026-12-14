"""Replay every update. Keep full event features only for the deployed tests."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from indicator_data import OUT, RAW, arrays, save, windows


def run(task):
    row, opt, keep = task
    w = row["window"]
    d = RAW / w
    a = arrays(w)
    end = int(row["finish_tick"]) - opt["horizon"] * int(row["period"])
    valid = np.flatnonzero((a["stream"] > 0) & (a["tick"] <= end))
    requested = opt["train_events"] if w.endswith("__o0") else opt["test_events"]
    sample = np.sort(np.random.default_rng(opt["seed"]).choice(valid, requested, replace=False))
    sample.astype("<u4").tofile(d / "sample.bin")
    stats = []
    for profile in opt["state"]:
        cfg = [str(x) for x in profile]
        counts = subprocess.check_output(
            [
                str(RAW / "state"),
                str(d),
                row["period"],
                *cfg,
                str(int(profile[0] == "32" and not keep)),
            ],
            text=True,
        )
        values = [int(v) for v in counts.strip().split(",")]
        assert len(a) == values[0]
        if profile[0] == "32":
            dense = np.memmap(d / "x32.bin", dtype="<u2", mode="r").reshape(-1, 32)
            assert len(dense) == len(a)
            assert np.array_equal(
                dense[sample], np.fromfile(d / "sample32.bin", "<u2").reshape(-1, 32)
            )
        stats.append(
            dict(
                window=w,
                **dict(zip(["tag", "slots", "shift", "delay", "fifo"], profile)),
                **dict(zip(["events", "hits", "evictions", "dropped", "peak"], values)),
            )
        )
    print("ready", w, flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--reuse-dense", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((OUT / "design.json").read_text())
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, [(r, cfg, args.reuse_dense) for r in windows()]))
    save("state.csv", [r for group in rows for r in group])
