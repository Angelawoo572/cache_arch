"""Add far checkpoints to path C and measure the complete system.

An arm is the selected plan with a few edits. One new line, farPath, gives
the checkpoint table its rows, the first remembered visit, the visits between
remembered lines, the length of the walk each line starts and the lines per
row (four in an arm named far_, eight in far8_). The relay's demand depth can
also be set to zero, and an arm ending in _nt leaves out the timeline and
its priority rule. The selected plan is far8_512_640_32_31_1_nt. Fast, the Indicator, A, B and every weight stay as
selected. The arm named base has the selected plan's bytes and must repeat
its cycles.

    python -B sim/far_live.py check
    python -B sim/far_live.py run --inputs walk_train --arms base,far8_512_640_32_31_1
    python -B sim/far_live.py run --inputs test --arms far8_512_640_32_31_1 --seeds 811,1627,3203,6419,12829 --jobs 36
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from batch_slots import paced
from split_live import PROBE, audit, committed, same
from tline_live import ROOT, OUT as TIMELINE, SEEDS, TEST, WINDOWS, length, selected
from tline_live import setup, online, read, write
from tline_priority import choice, config

OUT = TIMELINE.parent / "far"
RAW = ROOT / "raw/brain/far"
TAG = "far"
KEEP = ("cycles", "ipc", "rob_pending", "dram_bytes", "issued_btu", "used_btu", "late_btu",
        "load_commits", "l2_miss_loads", "in_service_l2_max")
OUTCOMES = ("issued", "filled", "used", "late", "unused")


def spec(arm):
    """Checkpoint geometry (rows, first, gap, walk, lines), the relay's demand depth, and whether the timeline stays."""
    if arm in ("base", "quiet"):
        return None, int(arm == "base"), True
    kind, *numbers = arm.split("_")
    timeline = numbers[-1] != "nt"
    rows, first, gap, walk, demand = map(int, numbers[:5])
    assert kind in ("far", "far8") and demand in (0, 1) and len(numbers) == 5 + (not timeline)
    return (rows, first, gap, walk, int(kind[3:] or 4)), demand, timeline


def plan(seed, arm):
    return RAW / f"plans/{seed}/{arm}.txt"


def build(seed, arm):
    geometry, demand, timeline = spec(arm)
    source = config(seed, choice())
    out = []
    for line in source.read_text().splitlines():
        t = line.split()
        if t[0] in ("timelineA", "walkPriority") and not timeline:
            continue
        if t[0] == "relay1":
            assert t[-2] == "1"
            t[-2] = str(demand)
            line = " ".join(t)
        out.append(line)
        if t[0] == "memoField" and geometry:
            out.append("farPath " + " ".join(map(str, geometry)))
    assert len(out) == len(source.read_text().splitlines()) + bool(geometry) - 2 * (not timeline)
    f = plan(seed, arm)
    text = "".join(x + "\n" for x in out)
    # Several inputs build the same plan at once. Replace the file in one step.
    if not f.exists() or f.read_text() != text:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(text)
        os.replace(tmp, f)
    if arm == "base":
        assert online.digest(f) == online.digest(source)
    return f


def simulate(name, seed, arm, summary=False):
    cfg = build(seed, arm)
    w = WINDOWS[name]
    job = online.request(w, arm, *length(w), cfg.parent)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd", hold="observe")
    r = online.run(job, TAG, summary)
    r.update(name=name, seed=seed, arm=arm, model_sha256=job["sha256"][str(cfg)])
    audit(r, "both")
    return r


def image(run):
    """Name of the simulator image that made a run, from the run's own record."""
    return Path(json.loads((ROOT / run / "complete.json").read_text())["gem5"]).name


def row(r):
    out = {k: r[k] for k in ("name", "seed", "arm", "window", "model_sha256", "run")}
    out["gem5"] = image(r["run"])
    out.update({k: r[k] for k in KEEP})
    for k in sorted(r):
        if k.startswith("learned_"):
            out[k.removeprefix("learned_")] = r[k]
    for level in (2, 3):
        for k in OUTCOMES:
            for p in ("a", "c", "root", "child"):
                out[f"{k}_{p}_l{level}"] = r[f"part_{k}_{p}_l{level}"]
    return out


def execute(tasks, limit, priority):
    old = committed()
    done, changed = [], []
    with ThreadPoolExecutor(limit) as pool:
        for i, (key, r) in enumerate(paced(pool, simulate, tasks, limit, priority=priority), 1):
            name, seed, arm = key
            note = ""
            if arm == "base" and (name, seed) in old:
                note = "same as committed"
                if not same(r, old[name, seed]):
                    note = "DIFFERENT from committed " + old[name, seed]["cycles"]
                    changed.append(key)
            done.append(row(r))
            print(i, "/", len(tasks), *key, int(r["cycles"]), "cycles",
                  r.get("learned_c_sent", 0), "C", r.get("learned_use_c", 0), "used",
                  r.get("learned_far_hits", 0), "far hits", note, flush=True)
    if changed:
        raise SystemExit(f"{len(changed)} base runs differ: {changed}")
    return done


def merge(rows):
    """Keep one row per run in the table of everything measured so far."""
    path = OUT / "runs.csv"
    table = {(r["name"], str(r["seed"]), r["arm"]): r for r in (read(path) if path.exists() else [])}
    table.update({(r["name"], str(r["seed"]), r["arm"]): r for r in rows})
    for r in table.values():
        # Rows written before the image was recorded.
        if not r.get("gem5"):
            r["gem5"] = image(r["run"])
    fields = sorted({k for r in table.values() for k in r})
    head = ["name", "seed", "arm", "gem5", "cycles", "ipc"]
    fields = head + [k for k in fields if k not in head]
    write(path, [{k: r.get(k, 0) for k in fields} for _, r in sorted(table.items())])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "run"))
    p.add_argument("--inputs", default="")
    p.add_argument("--arms", default="base")
    p.add_argument("--seeds", default=str(SEEDS[0]))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--priority", action="store_true")
    args = p.parse_args()
    setup()
    assert selected()
    if args.mode == "check":
        tasks = [(n, SEEDS[0], "base") for n in PROBE]
    else:
        names = list(TEST) if args.inputs == "test" else args.inputs.split(",")
        assert set(names) <= set(WINDOWS), set(names) - set(WINDOWS)
        seeds = [int(s) for s in args.seeds.split(",")]
        assert set(seeds) <= set(SEEDS)
        tasks = list(product(names, seeds, args.arms.split(",")))
    merge(execute(tasks, args.jobs, args.priority))
