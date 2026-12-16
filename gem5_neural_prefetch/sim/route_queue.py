"""Overlap fixed control runs with independent screens on the same host."""

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from route_trials import OUT, choose, jobs, run, write


def queue(limit, followup):
    # Controls have no role in choosing a model. As a slot opens, prefer a
    # ready early comparison to a control. Seal each stage before its successor.
    prereqs = {
        "control": (),
        "gate": ("address.json", "cuts.json"),
        "child": ("gate.json",),
    }
    if followup:
        prereqs = {
            "watch": ("gate.json",),
            "edges": ("observation.json",),
            "held": ("policy.json",),
            "paired": ("policy.json",),
        }
    remaining = {}
    total = {}
    collected = {}
    running = {}
    finished = set()
    with ThreadPoolExecutor(limit) as pool:
        while len(finished) < len(prereqs):
            for f in list(running):
                if not f.done():
                    continue
                phase, seed = running.pop(f)
                row = f.result()
                row.update(seed=seed, placement="L2")
                group = collected[phase]
                group.append(row)
                print(
                    "done",
                    phase,
                    len(group),
                    total[phase],
                    row["arm"],
                    seed,
                    row["window"],
                    time.ctime(),
                    flush=True,
                )
                if len(group) == total[phase]:
                    group.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
                    write(OUT / (phase + ".csv"), group)
                    if phase in ("gate", "child", "watch", "edges"):
                        choose(phase, group)
                    finished.add(phase)
                    print("complete", phase, time.ctime(), flush=True)
            for tag, need in prereqs.items():
                if tag not in total and all((OUT / file).is_file() for file in need):
                    remaining[tag] = list(jobs(tag))
                    total[tag] = len(remaining[tag])
                    collected[tag] = []
                    print("matrix", tag, total[tag], time.ctime(), flush=True)
            open_stage = next(
                (
                    k
                    for k in ("gate", "child", "control", "watch", "edges", "held", "paired")
                    if remaining.get(k)
                ),
                None,
            )
            if not open_stage or len(running) >= limit:
                time.sleep(4)
                continue
            # Leave room for the initial independently launched probe and A bank.
            count = subprocess.run(
                ["ps", "-C", Path(os.environ["GEM5_BIN"]).name + ",route_eval.opt", "-o", "pid="],
                capture_output=True,
                text=True,
            )
            free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            cap = limit if (OUT / "address.json").exists() else limit - 2
            if len(count.stdout.split()) >= cap or free < 13 * 1024 * 1024:
                time.sleep(4)
                continue
            phase = open_stage
            seed, job = remaining[phase].pop(0)
            print(
                "start",
                phase,
                total[phase] - len(remaining[phase]),
                total[phase],
                job["arm"],
                seed,
                job["window"],
                time.ctime(),
                flush=True,
            )
            f = pool.submit(run, job, "routing_" + phase, False)
            running[f] = (phase, seed)
            time.sleep(1.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, required=True)
    os.environ["NP_LOG_OUTCOMES"] = "1"
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    queue(args.jobs, args.followup)
