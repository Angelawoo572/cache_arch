"""Check for unintended comparison walks, and account for every pending cycle."""
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, mean, stdev

import numpy as np

from bst_live import OUT, QUERY, SEEDS, TREES, choices, online, read, run, setup
from bst_results import STATS
from query_inputs import TEST
from retain_results import checked, load, recover, report


def audit(name, archive):
    ref = load("micro_" + name + "__o0")
    ident = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    cfg = choices()["cmp_all"]
    data = []
    for seed in SEEDS:
        joint = recover(archive[name, "q_joint", seed])
        new = run(name, seed, "cmp_all", cfg, summary=True)
        for key in ("load_commits", "roi_insts"):
            assert new[key] == joint[key]
        for base in ("old", "b_only", "q_cross"):
            assert float(archive[name, base, seed]["roi_insts"]) == new["roi_insts"]
        before, p = checked(joint, ref, ident)
        after, q = checked(new, ref, ident)
        row = report(new, joint, after, before, ref.miss, q, p)
        for k in ("ipc", "dram"):
            row[k + "_vs_joint_pct"] = row.pop(k + "_vs_b_pct")
        for k in ("gained", "lost"):
            row[k + "_joint_pending"] = row.pop(k + "_b_pending")
        row["train_input"] = int(name == "tree")
        row["reference"] = joint["run"]
        row["joint_cycles"] = joint["cycles"]
        row["joint_rob_pending"] = joint["rob_pending"]
        row["joint_dram"] = joint["dram_bytes_per_ki"]
        row["joint_macs"] = joint.get("learned_macs", 0)
        for base in ("fast", "old", "b_only", "q_cross"):
            row[base + "_cycles"] = archive[name, base, 0 if base == "fast" else seed]["cycles"]
        for k in STATS:
            row[k] = new.get("learned_" + k, 0)
        for k in ("xlat_faults", "l1d_mshr_blocked_cycles_per_ki", "controller_avg_write_queue"):
            row[k] = new[k]
        # Match each load, including hits outside the original miss cohort.
        saved = p.astype(np.int64) - q.astype(np.int64)
        both = ref.miss & (before == 0) & (after == 0)
        neither = ref.miss & (before != 0) & (after != 0)
        row["both_pending_saved"] = int(saved[both].sum())
        row["neither_pending_saved"] = int(saved[neither].sum())
        row["outside_pending_saved"] = int(saved[~ref.miss].sum())
        for label in ("gained", "lost"):
            row[label + "_pending_saved"] = (row[label + "_joint_pending"]
                                             - row[label + "_new_pending"])
        assert sum(row[k + "_pending_saved"] for k in
                   ("both", "neither", "outside", "gained", "lost")) == row["pending_saved"]
        for k in ("commit_cycles", "preissue", "returned", "nonload", "orphan"):
            field = "rob_" + k
            row[field + "_saved"] = joint[field] - new[field]
        row["other_cycles_saved"] = row["cycles_saved"] - row["pending_saved"]
        data.append(row)
    print(name, len(data), "verified", flush=True)
    return data


def summarize(group, rows):
    def total(k):
        return sum(float(d[k]) for d in rows)

    def rate(a, b):
        return 100 * a / b if b else ""

    r = dict(group=group, pairs=len(rows))
    for base in ("joint", "fast", "b_only", "old", "q_cross"):
        fits = [geometric_mean(float(d[base + "_cycles"]) / d["cycles"]
                               for d in rows if d["seed"] == s) for s in SEEDS]
        r["ipc_vs_" + base + "_pct"] = 100 * (geometric_mean(fits) - 1)
        r["sd_vs_" + base + "_pp"] = 100 * stdev(fits)
    r.update(wins=sum(d["cycles_saved"] > 0 for d in rows),
             ties=sum(d["cycles_saved"] == 0 for d in rows),
             losses=sum(d["cycles_saved"] < 0 for d in rows),
             accuracy=rate(total("useful"), total("issued")),
             timeliness=rate(total("useful"), total("useful") + total("late_issues")),
             coverage=rate(total("timely"), total("original_misses")),
             joint_coverage=rate(total("reference_timely"), total("original_misses")),
             macs_per_load=total("macs") / total("load_commits"),
             joint_macs_per_load=total("joint_macs") / total("load_commits"),
             pooled_dram_vs_joint_pct=rate(total("dram_bytes_per_ki") - total("joint_dram"),
                                           total("joint_dram")))
    for k in ("issued gained lost net cycles_saved pending_saved both_pending_saved "
              "neither_pending_saved gained_pending_saved lost_pending_saved outside_pending_saved "
              "other_cycles_saved rob_commit_cycles_saved rob_preissue_saved rob_returned_saved "
              "rob_nonload_saved rob_orphan_saved xlat_misses xlat_faults issue_full jobs_full").split() + STATS:
        r[k] = total(k) / len(SEEDS)
    for k in ("l1d_mshr_blocked_cycles_per_ki", "l2_mshr_blocked_cycles_per_ki",
              "l3_mshr_blocked_cycles_per_ki", "controller_avg_read_queue", "controller_avg_write_queue"):
        r[k] = mean(d[k] for d in rows)
    return r


if __name__ == "__main__":
    setup()
    index = {(d["name"], d["arm"], int(d["seed"])): d for d in read(QUERY / "joint_live.csv")}
    with ThreadPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(lambda n: audit(n, index), TEST) for r in batch]
    assert len(rows) == len(TEST) * len(SEEDS)
    for seed in SEEDS:
        assert len({r["model_sha256"] for r in rows if r["seed"] == seed}) == 1
    # The four tree inputs were executed once, with results also used in the source study.
    trees = {(d["name"], int(d["seed"])): d for d in read(OUT / "live.csv") if d["arm"] == "cmp_all"}
    for r in rows:
        if r["name"] in TREES:
            d = trees[r["name"], r["seed"]]
            assert r["run"] == d["run"] and r["net"] == int(d["net"])
    groups = {n: [n] for n in TEST}
    groups.update(trees=TREES, held_out_trees=TREES[1:],
                  non_trees=[n for n in TEST if n not in TREES], all_inputs=TEST)
    online.write(OUT / "transfer_live.csv", rows)
    online.write(OUT / "transfer.csv", [summarize(label, [r for r in rows if r["name"] in names])
                                         for label, names in groups.items()])
