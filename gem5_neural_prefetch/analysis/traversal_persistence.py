#!/usr/bin/env python3
"""Align outcomes across the distance sweep, keeping work and H/W/B fixed.

These are post-hoc intersections of real runs. They are not a simulation of a
dynamic chooser. Consumers at different distances can see different lead times.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from traversal_opportunity import read, write
from traversal_score import STUDY, Snapshot, labels, residual
from traversal_rollup import arm_name, require

DISTANCES = (1, 2, 4, 8, 16, 32, 64, 128)
FIXED = DISTANCES.index(64)


def partition(outcomes):
    require(outcomes.ndim == 2 and np.all((outcomes >= 0) & (outcomes <= 3)),
            "invalid outcome matrix")
    timely = (outcomes == 0).any(axis=0)
    hard = residual(outcomes).all(axis=0)
    return {"ever_timely": timely, "always_residual": hard, "other_no_timely": ~(timely | hard)}


def check_snapshot(s, idx, expected):
    counts = np.bincount(s.outcome[idx], minlength=4).tolist()
    require(counts == [int(expected[k]) for k in ("timely", "late", "miss", "other")], s.name)
    require(float(expected["cycles"]) == s.cycles, s.name)


def collect(root, window):
    rows = {}
    for suffix in ("pair_b2", "sweep_b2"):
        p = root / "scored" / (window + "__" + suffix)
        require((p / "verified.json").is_file(), window)
        for r in read(p / "tables/windows.csv"):
            rows[r["arm"]] = r
    runs = root / "runs"

    def load(arm):
        return Snapshot(runs / f"{window}__{arm}", arm)

    nopf = load("nopf")
    idx = np.flatnonzero(nopf.original)
    fast = load(arm_name("fast"))
    fast.verify(nopf)
    check_snapshot(fast, idx, rows[fast.name])
    fast_residual = residual(fast.outcome[idx])
    (group, reasons, _), (_, site, table, _, _) = labels(nopf, fast, root, STUDY / "raw/tools/np_slice")
    del group, fast
    info = {k: reasons[k][idx] for k in ("value_any", "value_cross_pc", "value_other_page")}
    del reasons
    data = []
    for d in DISTANCES:
        run = load(arm_name(d=d))
        run.verify(nopf)
        check_snapshot(run, idx, rows[run.name])
        data.append((run.outcome[idx].astype(np.int8), run.stall[idx]))
        del run
    del nopf
    ys = np.stack([pair[0] for pair in data])
    parts = partition(ys)
    always = parts["always_residual"]
    every = (ys == 2).all(axis=0)
    masks = dict(all=np.ones(len(idx), dtype=bool), fast_residual=fast_residual,
                 value_any=info["value_any"], no_exact_value=~info["value_any"],
                 value_cross_pc=info["value_cross_pc"], value_other_page=info["value_other_page"])
    results = []
    for d, (y, stall) in zip(DISTANCES, data):
        for name, select in masks.items():
            current = select & residual(y)
            fixed_t = ys[FIXED] == 0
            item = dict(window=window, distance=d, subset=name, original=int(select.sum()),
                        timely=int((select & (y == 0)).sum()),
                        gained_vs_d64=int((select & (y == 0) & ~fixed_t).sum()),
                        lost_vs_d64=int((select & (y != 0) & fixed_t).sum()),
                        residual=int(current.sum()), residual_stall=float(stall[current].sum()))
            for category, mask in {**parts, "all_eight_miss": every}.items():
                chosen = current & mask
                item[category] = int(chosen.sum())
                item[category + "_stall"] = float(stall[chosen].sum())
            require(sum(item[k] for k in parts) == item["residual"], window)
            require(item["timely"] - int((select & fixed_t).sum()) ==
                    item["gained_vs_d64"] - item["lost_vs_d64"], window)
            if name == "all":
                # Site keys include both PCs and the transform, or just the
                # consumer PC if no exact value relation was available.
                scores = np.bincount(site[always], weights=stall[always], minlength=len(table))
                if scores.size and scores.max() > 0:
                    i = int(scores.argmax())
                    item.update({"top_" + k: v for k, v in table[i].items()})
                    item.update(top_stall=float(scores[i]), top_count=int((always & (site == i)).sum()))
            results.append(item)
    return results


def dump(path, rows):
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                             lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def merge(directory, report):
    wins = sorted(set(r["window"] for r in read(report / "validation.csv")))
    require(len(wins) == 20, wins)
    rows = []
    for w in wins:
        data = read(directory / (w + ".csv"))
        require({r["window"] for r in data} == {w} and len(data) == len(DISTANCES)*6, w)
        for d in DISTANCES:
            by = {r["subset"]: r for r in data if int(r["distance"]) == d}
            require(len(by) == 6, (w, d))
            for k in ("residual", "ever_timely", "always_residual", "other_no_timely"):
                require(int(by["all"][k]) == int(by["value_any"][k])
                        + int(by["no_exact_value"][k]), (w, d, k))
        rows.extend(data)
    summary = []
    for suite in ("gap", "micro"):
        for d in DISTANCES:
            for name in sorted({r["subset"] for r in rows}):
                sub = [r for r in rows if int(r["distance"]) == d and r["subset"] == name
                       and r["window"].startswith(suite + "_")]
                record = dict(suite=suite, distance=d, subset=name, windows=len(sub))
                for col in list(rows[0])[3:]:
                    if col.startswith("top_"):
                        continue
                    cast = float if col.endswith("_stall") else int
                    record[col] = sum(cast(r[col]) for r in sub)
                summary.append(record)
    dump(report / "persistence.csv", rows)
    write(report / "persistence_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY / "raw/m9/pcid_v1")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--window")
    group.add_argument("--merge", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.out)
    else:
        if Path(args.window).name != args.window or args.out.exists():
            parser.error("expected one window ID and a new file")
        dump(args.out, collect(args.root, args.window))
