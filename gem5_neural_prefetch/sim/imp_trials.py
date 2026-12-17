"""Compare Fast + full-line IMP on the checkpoints used for neural transfer.

Only early graph windows participate in selection. Preserve the paper's
default maximum lead even when a different setting wins the early sweep.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from statistics import geometric_mean

from batch_slots import paced
from dual_data import EARLY
from group_trials import OUT as GROUPS
from group_trials import STUDY, publish, read
from online_runs import request, run, write
from transfer_inputs import OUT as TRANSFER
from transfer_inputs import length
from transfer_trials import GRAPH, TARGETS

OUT = TRANSFER.parent / "imp"
DEFAULT = "imp16"
# Fig. 16 in Yu et al. plus the longer lead in our B timing experiment.
DISTANCES = (4, 8, 16, 32, 64)
ARMS = tuple(f"imp{d}" for d in DISTANCES)


def rank(rows):
    index = {(r["arm"], r["window"]): r for r in rows}
    assert len(index) == len(rows) and set(index) == {(a, w) for a in ARMS for w in EARLY}
    summary = []
    for a, d in zip(ARMS, DISTANCES, strict=True):
        part = [index[a, w] for w in EARLY]
        assert all(int(r["imp_distance"]) == d and int(r["seed"]) == 0 for r in part)

        def ratio(field):
            return geometric_mean(
                float(r[field]) / float(index[DEFAULT, r["window"]][field]) for r in part
            )

        summary.append(dict(
            arm=a, max_distance=d, windows=len(part), ipc_ratio=ratio("ipc"),
            dram_ratio=ratio("dram_bytes_per_ki"),
            roots=sum(int(r["learned_roots_sent"]) for r in part),
            children=sum(int(r["learned_children_sent"]) for r in part),
            pairs=sum(int(r["imp_two_way"]) for r in part),
            chains=sum(int(r["imp_two_level"]) for r in part),
        ))
    # Ties prefer lower measured traffic and then a shorter lead.
    return sorted(summary, key=lambda r: (-r["ipc_ratio"], r["dram_ratio"], r["max_distance"]))


def finalists():
    best = rank(read(OUT / "early_runs.csv"))[0]["arm"]
    return tuple(dict.fromkeys((DEFAULT, best)))


def one(w, arm, summary, buffered=False):
    desc = OUT / "models"
    if buffered:
        desc = desc / "buffer"
    job = request(w, arm, *length(w), desc)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    r = run(job, "imp_buffer" if buffered else "imp", summary)
    r.update(seed=0, placement="L2")
    assert r["imp_distance"] == int(arm[3:]) and r["learned_loads"] == r["load_commits"]
    assert r["learned_roots_sent"] + r["learned_children_sent"] == r["issued_btu"]
    assert r["imp_admitted"] <= r["imp_offers"] <= r["imp_reads"]
    assert r["imp_second_level_sent"] <= r["learned_children_sent"]
    if buffered:
        info = json.loads((STUDY / r["run"] / "m5out/run_info.json").read_text())
        assert r["imp_update_capacity"] == info["o3_sizes"]["LQEntries"]
    assert r["imp_output_capacity"] == 8 and r["imp_launch_spacing"] == 4
    assert not r["issued_btu_l3"] and not r["learned_local_sent"]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("pilot", "early", "later", "audit", "buffer"))
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.phase == "audit":
        from group_audit import check_by_window, verify

        rows = read(OUT / "early_runs.csv")
        with ProcessPoolExecutor(args.jobs) as pool:
            stamps = check_by_window(pool, verify, rows)
        assert len({r["manifest"] for r in stamps}) == len(rows)
        write(OUT / "early_audit.csv", stamps)
        write(OUT / "early.csv", rank(rows))
        return
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    desc = OUT / "models"
    desc.mkdir(parents=True, exist_ok=True)
    for a, d in zip(ARMS, DISTANCES, strict=True):
        publish(desc / (a + ".txt"), f"imp1 {d}\n")
    if args.phase == "pilot":
        # This full-window smoke test is reused in the final measurements.
        jobs = [("micro_csr__o0", DEFAULT, args.summary_only)]
    elif args.phase == "buffer":
        # Keep the published maximum lead. Only widen pending training writes.
        prior = read(GROUPS / "head.csv")[0]
        machine = json.loads((STUDY / prior["run"] / "m5out/run_info.json").read_text())
        capacity = int(machine["o3_sizes"]["LQEntries"])
        (desc / "buffer").mkdir(exist_ok=True)
        publish(desc / "buffer" / (DEFAULT + ".txt"), f"imp1 {DEFAULT[3:]} {capacity}\n")
        jobs = [(w, DEFAULT, args.summary_only, True) for w in TARGETS + GRAPH]
    elif args.phase == "early":
        jobs = [(w, a, args.summary_only) for w in EARLY for a in ARMS]
    else:
        jobs = [(w, a, args.summary_only) for w in TARGETS + GRAPH for a in finalists()]
    rows = []
    print(args.phase, len(jobs), flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for _, r in paced(pool, one, jobs, args.jobs):
            rows.append(r)
            print(len(rows), len(jobs), r["window"], r["arm"], round(r["ipc"], 7),
                  r["imp_primary"], r["imp_offers"], r["learned_roots_sent"],
                  r["learned_children_sent"], flush=True)
    if args.phase == "pilot":
        (row,) = rows
        assert row["imp_offers"] and row["learned_children_sent"] and row["reads"]
        return
    rows.sort(key=lambda r: (r["window"], r["imp_distance"]))
    if args.phase == "early":
        write(OUT / "early_runs.csv", rows)
        table = rank(rows)
        write(OUT / "early.csv", table)
        print("Maximum leads for final evaluation", finalists())
    elif args.phase == "buffer":
        write(OUT / "buffer_runs.csv", rows)
    else:
        write(OUT / "runs.csv", rows)


if __name__ == "__main__":
    main()
