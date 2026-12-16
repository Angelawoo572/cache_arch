"""Join shadow predictions with held-back future demand and first-use evidence."""

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import EARLY, FROZEN, LATER, WINDOWS, boundary
from brain_coverage import DATA, source
from brain_overlap import live
from route_trials import OUT, ROOT, SEEDS, STUDY, WORK, read, write

ROWS = np.dtype(
    [
        ("x", "i1", 16),
        ("query", "<u4"),
        ("target", "<u4"),
        ("possible", "<u4"),
        ("split", "u1"),
        ("lane", "u1"),
        ("multi", "u1"),
        ("nonempty", "u1"),
    ]
)


def label(run):
    w = run["window"]
    assert w in EARLY or w in LATER
    archive = DATA / (w + ".u8")
    ref = source(w, archive.stat().st_size)
    combined = live(run, ref)
    assert len(combined) == int(run["load_commits"])
    combined.tofile(WORK / (w + ".paired"))
    index = int(np.searchsorted(ref[:, 6], boundary(w))) if w in EARLY else 0
    clock = np.memmap(WORK / (w + ".clock"), "<u4", "r").reshape(-1, 3)
    assert len(clock) == len(ref) and (clock[1:, 0] >= clock[:-1, 0]).all()
    path = WORK / (w + ".choices")
    assert path.stat().st_size % 56 == 0 and path.stat().st_size > 0
    seed = SEEDS[0]
    a = (
        (ROOT / "a/models" / f"omit_{w.split('_')[1]}_{seed}.txt")
        .read_text()
        .splitlines()[0]
        .split()
    )
    c = (ROOT / "c/models" / f"full_{seed}.txt").read_text().splitlines()[1].split()
    query = 2 + int(c[2])
    # Matched fresh lookup, ML compute, dispatch, translation and handoff.
    # The local bank read needs one extra cycle. B includes a second handoff,
    # private field read and transform. Extra queue delay is measured live.
    handoff = 1 + 3 + 1
    local = query + 1 + int(a[12]) + handoff
    linked = query + handoff + 10 + 2 + handoff
    span = int(a[2]) + (int(a[1]) - 1) * int(a[3])
    args = [
        WORK / "label",
        WORK / w,
        STUDY / "raw/m11" / w / "load.bin",
        archive,
        WORK / (w + ".paired"),
        WINDOWS[w]["period"],
        index,
        FROZEN["horizon"],
        local,
        linked,
        span,
        WORK / (w + ".targets"),
    ]
    subprocess.run(list(map(str, args)), check=True)
    rows = np.memmap(args[-1], ROWS, "r")
    assert rows["query"].max() < len(ref)
    result = []
    for lane, mask in (
        ("local", rows["lane"] == 0),
        ("child", rows["lane"] > 0),
        ("multi", rows["multi"] > 0),
    ):
        for suffix in [0, 1]:
            keep = mask & (rows["split"] == suffix)
            ids = rows["target"][keep]
            if not suffix:
                assert not (ids >= index).any()
            elif ids.any():
                assert (ids[ids > 0] > index).all()
            result.append(
                {
                    "window": w,
                    "head": lane,
                    "split": suffix,
                    "loads": len(ref),
                    "split_ordinal": index,
                    "samples": int(keep.sum()),
                    "nonempty": int(rows["nonempty"][keep].sum()),
                    "reachable": int(np.count_nonzero(rows["possible"][keep])),
                    "positive": int(np.count_nonzero(ids)),
                    "distinct": len(np.unique(ids[ids > 0])),
                    "local_delay": local,
                    "child_delay": linked,
                }
            )
    print(w, len(rows), [r["positive"] for r in result], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--later", action="store_true")
    opt = parser.parse_args()
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_labels.cc",
            "-o",
            WORK / "label",
        ],
        check=True,
    )
    prefix = "joint_" if opt.later else ""
    phase = LATER if opt.later else EARLY
    probes = read(OUT / (prefix + "probe.csv"))
    assert len(probes) == len(phase) and {r["window"] for r in probes} == set(phase)
    with ProcessPoolExecutor(opt.jobs) as pool:
        write(
            OUT / (prefix + "examples.csv"), [r for task in pool.map(label, probes) for r in task]
        )
