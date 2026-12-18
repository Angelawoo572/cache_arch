"""Compare temporal A with the identical Fast+B policy and simulator per seed.

    python sim/temporal_live.py --arms b_only --jobs 8
    python sim/temporal_live.py --arms timing pending --jobs 8
    python sim/temporal_live.py --summary
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import online_runs as online
from brain_overlap import live
from group_trials import publish, read
from route_coverage import breakdown
from temporal_inputs import check_run
from temporal_trials import NAMES, OUT, RAW, ROOT, SEEDS, TRAIN, setup

EVAL = [name for name in NAMES if name not in TRAIN]
from trace_io import read_trace
from transfer_inputs import length
from transfer_links import load
from transfer_trials import build, installed

CONTROL = "b_only"
ARMS = [CONTROL, "timing", "pending"]


def prepare(name, arm, seed):
    window = f"micro_{name}__o0"
    if arm == CONTROL:
        job = build(window, arm, seed)
    else:
        model = RAW / "models" / str(seed) / (arm + ".txt")
        folder = RAW / "descriptors" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        base = installed(seed, CONTROL).read_text().rstrip()
        publish(folder / (arm + ".txt"), f"{base}\nsuccessor1 {model}\n")
        job = online.request(window, arm, *length(window), folder)
        job["args"] += ["--ml-dest", "L2"]
        job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
        assert job["sha256"][str(model)] == online.digest(model)
    job["hold"] = "observe"
    return job


def one(name, arm, seed, summary):
    # During concurrent capture, the checkpoint is not usable until the
    # producer has finished writing memory. The baseline row marks completion.
    if not summary:
        for _ in range(900):
            if (RAW / name / "baselines.csv").is_file():
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"Missing temporal control for {name}")
    job = prepare(name, arm, seed)
    row = online.run(job, "temporal_live", summary)
    row.update(name=name, seed=seed, placement="L2", train_input=int(name in TRAIN))
    if arm != CONTROL:
        model = RAW / "models" / str(seed) / (arm + ".txt")
        row["model_sha256"] = job["sha256"][str(model)]
    if not summary:
        online.write(RAW / "live" / name / str(seed) / (arm + ".csv"), [row])
    return row


def checked(row, ref, identity):
    check_run(row, row["window"], ref.period, len(identity))
    log = ROOT / row["run"] / "m5out"
    rob = read_trace(log / "rob_head.bin", "<u4").reshape(len(identity), 8)
    for i, field in enumerate(("preissue", "pending", "returned", "overlap")):
        assert int(rob[:, i].sum()) == row["rob_" + field]
    return live(row, identity), rob[:, 1].copy()


def report(row, control, outcome, before, original, pending, prior):
    counts = breakdown(before, outcome, original)
    assert counts["timely"] - counts["reference_timely"] == counts["net"]

    def percent(num, den):
        return 100 * num / den if den else ""

    def change(key):
        return percent(row[key] - control[key], control[key])

    def total(stat):
        return sum(row[stat + "_" + unit] for unit in ("stride", "spp", "btu"))

    # Fast+B wait on the rescued loads is a descriptive exposure measure.
    # Only the complete execution reports the net change in CPU cycles.
    gained = original & (before != 0) & (outcome == 0)
    lost = original & (before == 0) & (outcome != 0)
    assert gained.sum() == counts["gained"] and lost.sum() == counts["lost"]
    useful, late = total("used"), total("late")
    results = dict(
        ipc_vs_b_pct=change("ipc"), dram_vs_b_pct=change("dram_bytes_per_ki"),
        cycles_saved=control["cycles"] - row["cycles"],
        pending_saved=control["rob_pending"] - row["rob_pending"],
        gained_b_pending=int(prior[gained].sum()), gained_new_pending=int(pending[gained].sum()),
        lost_b_pending=int(prior[lost].sum()), lost_new_pending=int(pending[lost].sum()),
        issued=total("issued"), useful=useful, late_issues=late,
        accuracy=percent(useful, total("issued")), timeliness=percent(useful, useful + late),
        coverage=percent(counts["timely"], counts["original_misses"]),
        macs_per_load=row.get("learned_macs", 0) / row["load_commits"],
        **counts,
    )
    for key in (
        "name window seed arm train_input run model_sha256 cycles ipc roi_insts load_commits "
        "rob_pending rob_preissue rob_returned rob_overlap issued_btu used_btu late_btu "
        "issue_full jobs_full xlat_hits xlat_misses xlat_rejected l2_mshr_blocked_cycles_per_ki "
        "l3_mshr_blocked_cycles_per_ki controller_avg_read_queue dram_bytes_per_ki"
    ).split():
        results[key] = row.get(key, "")
    for key in (
        "local_sent use_local roots_sent children_sent linked_scored pass_b mac_indicator "
        "mac_a mac_b mac_drops mac_wait decision_drops jump_lookups jump_hits jump_grants "
        "jump_proposed jump_read_conflicts jump_write_drops"
    ).split():
        results["learned_" + key] = row.get("learned_" + key, 0)
    return results


def matched(rows, names, arms, seeds):
    index = {(r["name"], r["arm"], r["seed"]): r for r in rows}
    for name in names:
        ref = load(f"micro_{name}__o0")
        identity = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
        for seed in seeds:
            control = index[name, CONTROL, seed]
            before, prior = checked(control, ref, identity)
            if seed == SEEDS[0]:
                # Detect any change to the baseline when enabling the new extension.
                shadow, = [r for r in read(RAW / name / "baselines.csv") if r["arm"] == CONTROL]
                assert float(shadow["cycles"]) == control["cycles"]
                assert np.array_equal(live(shadow, identity), before)
            for arm in arms:
                row = index[name, arm, seed]
                y, pending = (before, prior) if arm == CONTROL else checked(row, ref, identity)
                yield report(row, control, y, before, ref.miss, pending, prior)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="+", default=EVAL, choices=EVAL)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS+["compact"])
    p.add_argument("--seeds", nargs="+", default=SEEDS, type=int, choices=SEEDS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--summary", action="store_true", help="Read cached jobs only")
    p.add_argument("--output", type=Path, help="Override the matched report path")
    opt = p.parse_args()
    setup()
    names, arms, seeds = [list(dict.fromkeys(items)) for items in (opt.names, opt.arms, opt.seeds)]
    if opt.summary and CONTROL not in arms:
        arms.insert(0, CONTROL)
    full = set(names) == set(EVAL) and set(arms) == set(ARMS) and set(seeds) == set(SEEDS)
    todo = [(n, a, s) for s in seeds for n in names for a in arms]
    rows = []
    with ThreadPoolExecutor(opt.jobs) as pool:
        jobs = [pool.submit(one, *key, opt.summary) for key in todo]
        for job in as_completed(jobs):
            r = job.result()
            rows.append(r)
            if not opt.summary:
                print(len(rows), "/", len(jobs), r["name"], r["seed"], r["arm"],
                      int(r["cycles"]), "cycles", r.get("learned_local_sent", 0), "A sent", flush=True)
    if opt.summary or full:
        result = list(matched(rows, names, arms, seeds))
        path = opt.output or (OUT / "live.csv" if full else RAW / "live/selected.csv")
        online.write(path, result)
        print(len(result), "aligned runs", path, flush=True)


if __name__ == "__main__":
    main()
