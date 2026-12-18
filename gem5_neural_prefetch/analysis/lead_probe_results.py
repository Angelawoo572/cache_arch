"""Verify load identities across the held-out lead-distance experiments."""
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, stdev, mean

import numpy as np

from lead_probe import read, OUT, QUERY, online, BRANCH, SEEDS, setup
from retain_results import load, checked, report, recover


def case(n, archive, prior):
    ref = load("micro_" + n + "__o0")
    ids = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    data = []
    for s in SEEDS:
        baseline = archive[n, s, "neural"]
        orig = recover(baseline)
        before, p = checked(orig, ref, ids)
        old = recover(prior[n, s])
        old_t, old_p = checked(old, ref, ids)
        assert old["cycles"] == orig["cycles"]
        assert np.array_equal(before, old_t) and np.array_equal(p, old_p)
        for (name, seed, arm), r in archive.items():
            if n != name or s != seed:
                continue
            cur = recover(r)
            now, q = checked(cur, ref, ids)
            assert cur["roi_insts"] == orig["roi_insts"]
            row = dict(r)
            audit = report(cur, orig, now, before, ref.miss, q, p)
            row.update(reference=orig["run"], verified_joint=old["run"], baseline_cycles=orig["cycles"],
                       ipc_vs_neural_pct=100*(orig["cycles"]/cur["cycles"] - 1),
                       dram_vs_neural_pct=audit["dram_vs_b_pct"])
            for k in ("timely original_misses late_issues gained lost net pending_saved cycles_saved "
                      "accuracy timeliness coverage macs_per_load").split():
                row[k] = audit[k]
            assert row["issued"] == str(audit["issued"])
            data.append(row)
    print(n, len(data), "verified", flush=True)
    return data


def aggregate(names, label, rows, arm):
    batch = [r for r in rows if r["name"] in names and r["arm"] == arm]
    assert len(batch) == len(SEEDS) * len(names)
    def total(k):
        return sum(float(r[k]) for r in batch)
    fits = [geometric_mean(r["baseline_cycles"]/float(r["cycles"]) for r in batch
                           if int(r["seed"]) == s) for s in SEEDS]
    d = dict(group=label, arm=arm, pairs=len(batch),
             ipc_vs_neural_pct=100*(geometric_mean(fits)-1),
             sd_pp=100*stdev(fits), wins=sum(r["cycles_saved"] > 0 for r in batch),
             ties=sum(r["cycles_saved"] == 0 for r in batch),
             losses=sum(r["cycles_saved"] < 0 for r in batch),
             accuracy=100*total("used")/total("issued"),
             timeliness=100*total("used")/(total("used") + total("late")),
             coverage=100*total("timely")/total("original_misses"),
             dram_vs_neural_pct=100*(geometric_mean(1+r["dram_vs_neural_pct"]/100 for r in batch)-1),
             macs_per_load=total("macs")/total("load_commits"))
    for k in ("gate_macs skip keys keys_returned full busy lead_0 lead_1 lead_2 lead_4 lead_8 "
              "lead_16 lead_32 lead_64 issued gained lost net pending_saved cycles_saved mac_wait "
              "mac_drops issue_full jobs_full xlat_misses").split():
        d[k] = total(k)/len(SEEDS)
    for k in ("controller_avg_read_queue l1d_mshr_blocked_cycles_per_ki "
              "l2_mshr_blocked_cycles_per_ki l3_mshr_blocked_cycles_per_ki").split():
        d[k] = mean(float(r[k]) for r in batch)
    return d


if __name__ == "__main__":
    setup()
    records = read(OUT/"test.csv") + read(OUT/"wide_test.csv")
    archive = {(r["name"], int(r["seed"]), r["arm"]): r for r in records}
    assert len(archive) == len(records)
    prior = {(r["name"], int(r["seed"])): r for r in read(QUERY/"joint_live.csv")
             if r["arm"] == "q_joint"}
    arms = list(dict.fromkeys(r["arm"] for r in records))
    for arm in arms:
        for s in SEEDS:
            assert len({archive[n, s, arm]["model_sha256"] for n in BRANCH}) == 1
    with ThreadPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(lambda n: case(n, archive, prior), BRANCH) for r in batch]
    groups = {n: (n,) for n in BRANCH}
    groups.update(all=BRANCH)
    online.write(OUT/"paired.csv", rows)
    online.write(OUT/"effects.csv", [aggregate(names, label, rows, arm)
                                      for label, names in groups.items() for arm in arms])
