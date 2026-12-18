"""Delay earlier results in temporal A after comparing two observed executions.

The default cohort contains newly timely NoPF misses with shorter issue-to-data
service under A than under Fast+B. Interventions test group sensitivity. They
do not assign the elapsed cycle change to individual loads or prefetch packets.
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import online_runs as online
from brain_overlap import live
from path_live import prepare, TRACES
from temporal_inputs import check_run
from temporal_trials import ROOT, SEEDS, setup
from trace_io import read_trace
from transfer_links import load

RAW = ROOT / "raw/brain/paths/delay"
OUT = ROOT / "measurement/brain/paths"


def read_logs(row, identity, plan):
    """Check retirement order, delay delivery and the per-load ROB ledger."""
    outcomes = live(row, identity)
    folder = ROOT / row["run"] / "m5out"
    n = len(identity)
    assert n == row["load_commits"] == row["hold_loads"] == row["rob_loads"]
    rob = read_trace(folder / "rob_head.bin", "<u4").reshape(n, 8)
    for i, key in enumerate(("preissue", "pending", "returned", "overlap")):
        assert int(rob[:, i].sum()) == row["rob_" + key]
    data = read_trace(folder / "hold.bin", "<u4").reshape(n, 4)
    flags = data[:, 3]
    assert np.all(flags <= 31)
    for bit, key in ((1, "data"), (2, "writebacks"), (4, "issued"),
                     (8, "planned"), (16, "applied")):
        assert np.count_nonzero(flags & bit) == row["hold_" + key]
    ids, dose = plan[:, 0], plan[:, 3]
    delivered = (flags & 16) != 0
    assert np.array_equal(ids, np.flatnonzero(flags & 8))
    assert np.array_equal(identity[ids], plan[:, 1:3])
    assert not np.any(delivered & ((flags & 8) == 0))
    assert np.array_equal(data[ids, 2], dose * delivered[ids])
    assert np.all(data[delivered, 1] >= data[delivered, 0].astype("u8") + data[delivered, 2])
    assert not row["hold_identity_errors"] and not row["hold_zero"]
    assert row["hold_applied"] + row["hold_missed"] == len(ids)
    assert row["hold_scheduled"] == row["hold_applied"] + row["hold_squashed"] + row["hold_pending"]
    assert int(data[:, 2].sum()) == row["hold_applied_cycles"]
    assert row["hold_planned_cycles"] == row["hold_applied_cycles"] + row["hold_missed_cycles"]
    assert row["hold_planned_cycles"] == int(dose.sum())
    return outcomes, data[:, 0].astype("i8"), (flags & 7) == 7, rob[:, :3].copy()


def trial(key, tag, cohort, summary):
    name, arm, seed = key
    job = prepare(name, arm, seed)
    baseline = prepare(name, "b_only", seed)
    assert job["window"] == baseline["window"]
    assert job["inputs"] == baseline["inputs"]
    # Require the exact simulator, model bytes, placement and checkpoint. A
    # missing observation must never trigger a new baseline behind the scenes.
    control = online.run(baseline, tag, True)
    observed = online.run(job, tag, True)
    ref = load(job["window"])
    identity = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    for row in (control, observed):
        check_run(row, job["window"], ref.period, len(identity))
    empty = np.empty((0, 4), "<u8")
    b, b_service, b_valid, b_head = read_logs(control, identity, empty)
    a, a_service, a_valid, a_head = read_logs(observed, identity, empty)
    gap = ref.miss & np.isin(b, [1, 2])
    delta = b_service - a_service
    earlier = gap & b_valid & a_valid & (delta > 0)
    ids = np.flatnonzero(earlier & (a == 0) if cohort in ("gained", "link") else earlier)
    pair = {}
    if cohort == "link":
        # Post-hoc test of the second field in the same node. Every original
        # target must have an equal-dose counterpart. Never drop hard cases.
        first = ids
        ids = first + 1
        assert len(ids) and ids[-1]+1 < len(identity)
        fast = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1, 10)
        assert np.array_equal(fast[:, :2], identity)
        assert np.all(identity[first,1] >> 6 == identity[ids,1] >> 6)
        assert np.all(identity[first,1] != identity[ids,1])
        assert np.all(identity[ids+1,1] >> 6 != identity[ids,1] >> 6)
        assert np.all(fast[ids,9] == identity[ids+1,1])
        assert np.all(a_valid[ids] & b_valid[ids])
        assert np.array_equal(delta[ids], delta[first])
        key_pc, = np.unique(identity[first, 0])
        link_pc, = np.unique(identity[ids, 0])
        key_plan = np.column_stack((first.astype("<u8"),identity[first],delta[first].astype("<u8")))
        pair.update(key_pc=hex(int(key_pc)), link_pc=hex(int(link_pc)),
                    paired_plan_sha256=hashlib.sha256(key_plan).hexdigest(),
                    equal_dose_pairs=len(ids), unmarked_links=int((a[ids] == 3).sum()),
                    key_fast_pending=int(fast[first,8].sum()),
                    link_fast_pending=int(fast[ids,8].sum()),
                    key_control_pending=int(b_head[first,1].sum()),
                    key_observed_pending=int(a_head[first,1].sum()))
    plan = np.empty((len(ids), 4), "<u8")
    plan[:, 0], plan[:, 1:3], plan[:, 3] = ids, identity[ids], delta[ids]
    signature = hashlib.sha256(plan).hexdigest()
    result = dict(name=name, window=job["window"], seed=seed, arm=arm, cohort=cohort,
                  control=control["run"], observed=observed["run"],
                  baseline_gaps=int(gap.sum()), earlier=int(earlier.sum()),
                  targets=len(ids), newly_timely=int((a[ids] == 0).sum()),
                  plan_sha256=signature, planned_cycles=int(delta[ids].sum()),
                  control_cycles=control["cycles"], observed_cycles=observed["cycles"],
                  control_pending=control["rob_pending"], observed_pending=observed["rob_pending"],
                  observed_gain=control["cycles"]-observed["cycles"])
    result.update(pair)
    phases = ("preissue", "pending", "returned")
    for i,phase in enumerate(phases):
        result["control_target_"+phase]=int(b_head[ids,i].sum())
        result["observed_target_"+phase]=int(a_head[ids,i].sum())
    print(name, arm, seed, cohort, len(ids), "targets", flush=True)
    if not len(ids):
        result["status"] = "empty"
        return result

    path = RAW / job["window"] / str(seed) / f"{arm}_{cohort}_{signature[:16]}.bin"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not summary and not path.exists():
        plan.tofile(path)
    assert online.digest(path) == signature
    job["hold"] = str(path)
    job["sha256"][str(path)] = signature
    delayed = online.run(job, "path_delay", summary)
    manifest = ROOT / delayed["run"] / "complete.json"
    assert json.loads(manifest.read_text()) == job
    assert manifest.parent.name == online.digest(manifest)[:16]
    assert delayed["period"] == ref.period
    _, _, _, head = read_logs(delayed, identity, plan)
    # The hook withholds a result after cache return. Keep this phase separate.
    for i,phase in enumerate(phases):
        result["extra_target_"+phase]=int(head[ids,i].sum()) - result["observed_target_"+phase]
        result["extra_"+phase]=delayed["rob_"+phase]-observed["rob_"+phase]
    target = result["extra_target_pending"]
    total = delayed["rob_pending"] - observed["rob_pending"]
    result.update(status="partial" if delayed["hold_missed"] else "complete",
                  run=delayed["run"], delayed_cycles=delayed["cycles"],
                  delayed_pending=delayed["rob_pending"], extra_pending=total,
                  extra_target_pending=target, extra_other_pending=total-target,
                  extra_cycles=delayed["cycles"]-observed["cycles"],
                  ipc_change_pct=100*(delayed["ipc"]/observed["ipc"]-1))
    for k in ("applied", "applied_cycles", "missed", "missed_cycles", "squashed",
              "squashed_released", "scheduled", "pending", "aliases", "identity_errors"):
        result["hold_" + k] = delayed["hold_" + k]
    print(name, arm, seed, result["status"], result["extra_cycles"], "extra cycles", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="+", default=["walk_test"])
    p.add_argument("--arms", nargs="+", default=["path_time", "path_rob"])
    p.add_argument("--seeds", nargs="+", default=SEEDS[:1], type=int, choices=SEEDS)
    p.add_argument("--cohort", choices=["gained", "earlier", "link"], default="gained")
    p.add_argument("--tag", default="path_live")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--follow", action="store_true", help="Wait for the corresponding live jobs")
    p.add_argument("--output", type=Path)
    opt = p.parse_args()
    setup()
    keys = [(name,arm,seed) for name,seed,arm in product(opt.names,opt.seeds,opt.arms)]
    def run(k):
        name, arm, seed = k
        if opt.follow:
            for choice in ("b_only", arm):
                done = RAW.parent / "live" / name / str(seed) / (choice + ".csv")
                while not done.exists():
                    time.sleep(5)
        return trial(k, opt.tag, opt.cohort, opt.summary)
    with ThreadPoolExecutor(opt.jobs) as pool:
        rows = list(pool.map(run, keys))
    filename = "delay.csv" if opt.cohort == "gained" else f"delay_{opt.cohort}.csv"
    online.write(opt.output or OUT / filename, rows)


if __name__ == "__main__":
    main()
