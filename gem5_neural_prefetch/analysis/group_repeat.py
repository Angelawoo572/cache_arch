"""Separate the existence of a rescue from the ability to forecast it.

Choose opportunities on the first fit's single-path runs. Measure retention on
the other fits and never use the combined arm to choose group membership.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from group_profile import GROUPS, NAMES, labels
from group_results import index
from group_traces import analyze, combine
from group_trials import OUT, SEEDS, WORK, windows, write

DISCOVERY = WORK / "discovery"
REST = "Remaining"


def assign(data, w):
    f = np.fromfile(DATA / (w + ".u8"), "u1")
    ref = source(w, len(f))
    y = labels(f, *(live(data[a, str(SEEDS[0]), w], ref) for a in ("spatial", "linked")))
    y.tofile(DISCOVERY / (w + ".u8"))
    earlier = np.fromfile(GROUPS / (w + ".u8"), "u1")
    tab = np.bincount(len(NAMES) * y + earlier, minlength=len(NAMES) ** 2).reshape(len(NAMES), -1)
    counts = [
        dict(
            window=w,
            group=REST if name == "Unseen" else name,
            loads=int(v.sum()),
            **dict(zip(NAMES, v, strict=True)),
        )
        for name, v in zip(NAMES, tab, strict=True)
    ]
    return {"window": w, "seed": SEEDS[0], "labels_sha256": hashlib.sha256(y).hexdigest()}, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    opt = parser.parse_args()
    data = index(("head", "isolated"))
    DISCOVERY.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(opt.jobs) as pool:
        masks = list(pool.map(partial(assign, data), windows()))
        write(OUT / "discovery.csv", [r for r, _ in masks])
        write(OUT / "profile_transfer.csv", [r for _, counts in masks for r in counts])
        meta = {r["window"]: r for r, _ in masks}
        tasks = [r for (a, s, w), r in data.items() if int(s) != SEEDS[0] and a != "adaptive"]
        # The two conventional executions are deterministic and shared.
        f = partial(analyze, metadata=meta, do_replay=True, partition=DISCOVERY, namespace="repeat")
        result = list(pool.map(f, tasks))
    rows = [r for part, _ in result for r in part]
    events = [r for _, stats in result for r in stats]
    for r in rows + events:
        if r["group"] == "Unseen":
            r["group"] = REST
    summary = combine(rows)
    for r in summary:
        assert r["seeds"] == (1 if r["arm"] in ("fast", "conventional") else len(SEEDS) - 1)
    write(OUT / "repeat_groups.csv", summary)
    write(OUT / "repeat_by_seed.csv", rows)
    write(OUT / "repeat_replay.csv", events)


if __name__ == "__main__":
    main()
