"""Merge M11's sparse compact routes with the dense M12 trigger history."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

from indicator_data import M11, RAW, STUDY, read, save, windows

NAMES = ("can_name", "timely128", "timelyObs", "stall128", "stallObs", "lead", "service", "leadObs")


def produce(row):
    win = row["window"]
    d = RAW / win
    old = STUDY / "raw/m11"
    subprocess.run(
        [
            str(RAW / "labels"),
            str(old / win),
            str(d),
            row["period"],
            row["finish_tick"],
            str(old / "options.txt"),
        ],
        check=True,
    )
    counts = read(d / "label_stats.csv")
    checks = [r for r in read(M11 / "taps.csv") if r["window"] == win]
    assert [r["tap"] for r in counts] == ["C", "P", "F", "all"]
    for r, old_row in zip(counts, checks):
        assert r["events"] == old_row["events"]
    assert counts[2]["eligible"] == checks[2]["typed_fills"]
    target = next(
        r
        for r in read(M11 / "windows.csv")
        if r["profile"] == "compact_unlimited" and r["window"] == win
    )
    assert counts[-1]["whole128"] == target["hit_count"]
    assert counts[-1]["whole128_ticks"] == target["hit_stall_ticks"]
    tmp = d / "labels.part"
    assert tmp.stat().st_size == int(counts[-1]["events"]) * len(NAMES) * 4
    tmp.replace(d / "labels.bin")
    print("labels", win, counts[-1]["events"], counts[-1]["whole128"], flush=True)
    return [dict(window=win, **r) for r in counts]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(produce, windows()) for r in group]
    for ref in read(M11 / "summary.csv"):
        if (
            ref["subset"] == "all"
            and ref["profile"] == "compact_unlimited"
            and ref["tap"] in ("C", "P", "F", "all")
        ):
            part = [r for r in rows if r["tap"] == ref["tap"]]
            assert sum(int(r["whole128"]) for r in part) == int(ref["hit_count"])
            assert sum(int(r["whole128_ticks"]) for r in part) == int(ref["hit_stall_ticks"])
    save("labels.csv", rows)
