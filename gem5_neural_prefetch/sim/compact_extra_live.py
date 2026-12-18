"""Run the same frozen A, B and Indicator as the 21-input suite.

Every invocation restores the historical checkpoint, instruction boundaries,
translation and L2 settings. A slot limit affects host throughput only.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time

from batch_slots import capacity
from compact_extra_inputs import (ALL, GRAPH, EXTRA, OUT, RAW, ROOT, SEEDS, TAG,
                                  fast, length, name, online, read, setup)
from transfer_trials import installed

PLAN = ROOT / "raw/brain/compact/plans"
ARM = "winner"


def plan(seed):
    cfg = PLAN / str(seed) / (ARM + ".txt")
    assert cfg.read_text().splitlines()[0] == installed(seed, "b_only").read_text().strip()
    spec, = [r for r in read(OUT.parent / 'compact/plans.csv')
             if r["arm"] == ARM and int(r["seed"]) == seed]
    assert online.digest(cfg) == spec["sha256"]
    return cfg


def execute(w, seed, summary=False):
    cfg = plan(seed)
    job = online.request(w, ARM, *length(w), cfg.parent)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True,
               log_codec="zstd", hold="observe")
    model = online.digest(cfg)
    assert job["sha256"][str(cfg)] == model
    result = online.run(job, TAG, summary)
    result.update(seed=seed, model_sha256=model, train_input=0, name=name(w))
    return result


def live(limit, slot_file):
    # Start one fit of every graph first. Within each wave start likely
    # longer simulations first. No timing estimate enters the predictor.
    graphs = sorted(GRAPH, key=lambda w: -fast(w)["cycles"])
    jobs = [(w, s) for suite in (graphs, EXTRA) for s in SEEDS for w in suite]
    assert len(set(jobs)) == len(jobs) == len(ALL) * len(SEEDS)
    issued = finished = 0
    active = {}
    with ThreadPoolExecutor(limit) as pool:
        while active or issued < len(jobs):
            cap = limit
            if slot_file and slot_file.is_file():
                cap = min(cap, int(slot_file.read_text()))
            target = capacity(len(active), cap)
            while len(active) < target and issued < len(jobs):
                w, seed = jobs[issued]
                active[pool.submit(execute, w, seed)] = (w, seed)
                issued += 1
            if not active:
                time.sleep(5)
                continue
            for f in wait(active, timeout=5, return_when=FIRST_COMPLETED).done:
                w, seed = active.pop(f)
                row = f.result()
                finished += 1
                print(finished, "/", len(jobs), w, seed, int(row["cycles"]),
                      "cycles", row["run"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, required=True)
    p.add_argument("--limit-file", action="store_true",
                   help="Also read the worker limit from raw/brain/compact_extra/slots")
    args = p.parse_args()
    setup()
    live(args.jobs, RAW / "slots" if args.limit_file else None)
