"""Which path does which job? Pair the four arms on the 35 inputs.

live.csv holds one row per gem5 run. Groups give every input equal weight
for IPC. Rates pool events over inputs and fits. Counts are means per fit.
The run with both paths must equal the committed run of the same plan.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, stdev

import numpy as np

from split_live import ARMS, OUT, OUTCOMES, SEEDS, TEST, committed, same, setup, simulate
from split_live import read, write
from temporal_live import checked
from tline_paired import group
from tline_results import archive, reference

BRAIN = OUT.parent
TIMELINE = BRAIN / "timeline"
OWNERS = {"a": "A", "c": "C", "root": "B producer", "child": "B consumer"}
UNITS = ("indicator", "a", "c", "b")
CONTENTION = ("mac_drops", "mac_wait", "decision_drops", "query_busy", "tl_deferred")
# What each path did. The relay counters separate its two triggers: a demand
# miss that returned, and a line that C itself requested from a remembered path.
ACTIVITY = ("query_keys", "query_nodes", "cmp_nodes", "jump_hits", "jump_proposed", "tl_hits",
            "tl_proposed", "relay_proposals", "relay_demand", "relay_seed", "relay_continued",
            "relay_miss_drops", "relay_full")
# Which arm adds a path to which. Each effect is a ratio of whole runs.
EFFECTS = {
    "a_alone": ("tree", "neither"),
    "c_alone": ("chase", "neither"),
    "a_beside_c": ("both", "chase"),
    "c_beside_a": ("both", "tree"),
    "both_paths": ("both", "neither"),
}


def measure(name, meta, prior):
    ref, ident, miss, fast, ft, _, nopf = reference(prior[name, SEEDS[0]])
    old = committed()
    misses = int(np.count_nonzero(miss))
    served = int(np.count_nonzero(miss & (ft == 0)))
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            now = simulate(name, seed, arm, summary=True)
            outcome, _ = checked(now, ref, ident)
            row = dict(name=name, seed=seed, arm=arm, family=meta["family"],
                       description=meta["description"], window=now["window"], run=now["run"],
                       model_sha256=now["model_sha256"], cycles=now["cycles"], ipc=now["ipc"],
                       roi_insts=now["roi_insts"], load_commits=now["load_commits"],
                       fast_run=fast["run"], fast_cycles=fast["cycles"], nopf_cycles=nopf,
                       ipc_vs_fast_pct=100 * (fast["cycles"] / now["cycles"] - 1),
                       ipc_vs_nopf_pct=100 * (nopf / now["cycles"] - 1),
                       original_misses=misses, fast_timely=served,
                       timely=int(np.count_nonzero(miss & (outcome == 0))),
                       gained=int(np.count_nonzero(miss & (ft != 0) & (outcome == 0))),
                       lost=int(np.count_nonzero(miss & (ft == 0) & (outcome != 0))),
                       rob_pending=now["rob_pending"], dram_bytes=now["dram_bytes"],
                       stats_instructions=now["stats_instructions"])
            for label, key in (("issued", "issued"), ("useful", "used"), ("late_issues", "late")):
                row[label] = sum(now[key + "_" + unit] for unit in ("stride", "spp", "btu"))
            for part in OWNERS:
                for k in OUTCOMES:
                    row[f"{part}_{k}"] = sum(now[f"part_{k}_{part}_l{level}"] for level in (2, 3))
            for unit in UNITS:
                row["mac_" + unit] = now.get("learned_mac_" + unit, 0)
            # Each path's first decision is charged to the Indicator's unit.
            row["a_gate_macs"] = now.get("learned_query_gate_macs", 0)
            row["c_gate_macs"] = now.get("learned_jump_gate_macs", 0)
            for k in CONTENTION + ACTIVITY:
                row[k] = now.get("learned_" + k, 0)
            if arm == "both":
                before = old[name, seed]
                row.update(committed_run=before["run"], committed_cycles=float(before["cycles"]),
                           same_as_committed=int(same(now, before)))
                assert row["timely"] == int(before["timely"]) or not row["same_as_committed"]
            rows.append(row)
    print(name, len(rows), "runs", flush=True)
    return rows


def ratio(a, b, scale=1):
    return scale * a / b if b else ""


def effects(rows, label):
    cycles = {(r["name"], r["seed"], r["arm"]): r["cycles"] for r in rows}
    names = list(dict.fromkeys(r["name"] for r in rows))
    out = dict(group=label, inputs=len(names))
    for key, (top, bottom) in EFFECTS.items():
        fits = [geometric_mean(cycles[n, s, bottom] / cycles[n, s, top] for n in names)
                for s in SEEDS]
        out[key + "_pct"] = 100 * (geometric_mean(fits) - 1)
        out[key + "_sd_pp"] = 100 * stdev(fits)
    # Above one, the two paths help more together than their separate gains predict.
    fits = [geometric_mean(cycles[n, s, "tree"] * cycles[n, s, "chase"]
                           / (cycles[n, s, "both"] * cycles[n, s, "neither"]) for n in names)
            for s in SEEDS]
    out["interaction_pct"] = 100 * (geometric_mean(fits) - 1)
    out["interaction_sd_pp"] = 100 * stdev(fits)
    return out


def summary(rows, label, arm):
    data = [r for r in rows if r["arm"] == arm]
    names = list(dict.fromkeys(r["name"] for r in data))
    assert len(data) == len(names) * len(SEEDS)

    def total(k):
        return sum(r[k] for r in data)

    out = dict(group=label, arm=arm, inputs=len(names))
    for base in ("fast", "nopf"):
        fits = [geometric_mean(r[base + "_cycles"] / r["cycles"] for r in data if r["seed"] == s)
                for s in SEEDS]
        out[f"ipc_vs_{base}_pct"] = 100 * (geometric_mean(fits) - 1)
        out[f"sd_vs_{base}_pp"] = 100 * stdev(fits)
    out["ipc"] = geometric_mean(r["ipc"] for r in data)
    out["coverage"] = ratio(total("timely"), total("original_misses"), 100)
    out["fast_coverage"] = ratio(total("fast_timely"), total("original_misses"), 100)
    out["accuracy"] = ratio(total("useful"), total("issued"), 100)
    out["timeliness"] = ratio(total("useful"), total("useful") + total("late_issues"), 100)
    out["dram_bytes_per_ki"] = ratio(total("dram_bytes"), total("stats_instructions"), 1000)
    learned = sum(total(p + "_used") for p in OWNERS)
    for part in OWNERS:
        used, late = total(part + "_used"), total(part + "_late")
        for k in OUTCOMES:
            out[f"{part}_{k}"] = total(f"{part}_{k}") / len(SEEDS)
        out[part + "_accuracy"] = ratio(used, total(part + "_issued"), 100)
        out[part + "_timeliness"] = ratio(used, used + late, 100)
        out[part + "_share_of_useful"] = ratio(used, learned, 100)
    loads = total("load_commits")
    for unit in UNITS:
        out[f"mac_{unit}_per_load"] = ratio(total("mac_" + unit), loads)
    out["a_macs_per_load"] = ratio(total("mac_a") + total("a_gate_macs"), loads)
    out["c_macs_per_load"] = ratio(total("mac_c") + total("c_gate_macs"), loads)
    for k in ("gained", "lost", "timely") + CONTENTION + ACTIVITY:
        out[k] = total(k) / len(SEEDS)
    return out


def storage():
    """Assign the committed byte ledgers to the part that owns each structure."""
    retain, = [r for r in read(BRAIN / "retain/cost.csv") if r["kind"] == "mlp"]
    query, = [r for r in read(BRAIN / "query/hardware.csv") if r["kind"] == "mlp"]
    compact, = [r for r in read(BRAIN / "compact/hardware.csv") if int(r["chosen"])]
    kind, = [r["kind"] for r in read(TIMELINE / "screen.csv") if int(r["chosen"])]
    history, = [r for r in read(TIMELINE / "hardware.csv") if r["kind"] == kind]
    remembered = int(retain["a_bytes"])
    assert remembered == sum(int(retain[k]) for k in (
        "gate_bytes", "rank_image_bytes", "rank_scratch_bytes", "path_bytes",
        "retention_bytes", "field_bytes", "memo_bytes"))
    shared = int(retain["shared_and_b_bytes"])
    # The compare stage replaced the key gate. Its base already holds the change.
    keys = int(compact["joint_over_fast"]) - remembered - shared
    assert int(query["existing_a"]) == remembered and int(query["b_and_shared"]) == shared
    rows = [
        dict(part="A", component="Key stream, level table and key walks", bytes=keys),
        dict(part="A", component="Comparison walks and subtree directory",
             bytes=int(compact["added"])),
        dict(part="C", component="Visit memory, rank, relay and memo", bytes=remembered),
        dict(part="C", component="Timeline table and encoder", bytes=int(history["added"])),
        dict(part="Arbiter", component="Walk priority threshold",
             bytes=int(history["priority_control"])),
        dict(part="B, Indicator and shared", component="Unchanged", bytes=shared),
    ]
    total = sum(r["bytes"] for r in rows)
    assert total == int(history["priority_over_fast"])
    for part in dict.fromkeys(r["part"] for r in rows):
        size = sum(r["bytes"] for r in rows if r["part"] == part)
        rows.append(dict(part=part, component="Total", bytes=size, share_pct=100 * size / total))
    rows.append(dict(part="All", component="Above Fast", bytes=total, share_pct=100.0))
    write(OUT / "hardware.csv", rows)
    return rows


def main(jobs):
    setup()
    index, prior = archive()
    assert set(index) == set(TEST)
    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for batch in pool.map(lambda n: measure(n, index[n], prior), index) for r in batch]
    assert len({r["run"] for r in rows}) == len(rows) == len(TEST) * len(SEEDS) * len(ARMS)
    write(OUT / "live.csv", rows)
    both = [r for r in rows if r["arm"] == "both"]
    write(OUT / "regression.csv", [
        {k: r[k] for k in ("name", "seed", "run", "cycles", "committed_run", "committed_cycles",
                           "same_as_committed")} for r in both])
    print(sum(r["same_as_committed"] for r in both), "of", len(both),
          "runs with both paths repeat the committed cycles", flush=True)
    sets = {"All": rows}
    for r in rows:
        sets.setdefault(group(r), []).append(r)
    labels = [k for k in sets if k != "All"] + ["All"]
    write(OUT / "groups.csv", [summary(sets[k], k, arm) for k in labels for arm in ARMS])
    write(OUT / "effects.csv", [effects(sets[k], k) for k in labels])
    names = list(index)
    write(OUT / "windows.csv", [
        dict(summary([r for r in rows if r["name"] == n], n, arm), family=index[n]["family"],
             description=index[n]["description"]) for n in names for arm in ARMS])
    write(OUT / "window_effects.csv", [effects([r for r in rows if r["name"] == n], n)
                                       for n in names])
    for r in storage():
        if r["component"] in ("Total", "Above Fast"):
            print(r["part"], r["bytes"], "bytes", flush=True)
    for r in read(OUT / "effects.csv"):
        print(r["group"], "A alone", r["a_alone_pct"][:7], "C alone", r["c_alone_pct"][:7],
              "both", r["both_paths_pct"][:7], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=5)
    main(p.parse_args().jobs)
