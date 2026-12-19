"""Run the complete system with tree path A, chase path C, both or neither.

An arm is the selected plan with whole lines removed. No weight, threshold or
table size changes. Fast, the Indicator and B stay on in every arm. The arm
with both paths has the selected plan's bytes and must repeat its cycles.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from batch_slots import paced
from tline_live import ROOT, OUT as TIMELINE, SEEDS, TEST, WINDOWS, length, selected
from tline_live import setup, online, read, write
from tline_priority import choice, config

OUT = TIMELINE.parent / "split"
RAW = ROOT / "raw/brain/split"
TAG = "split"
TREE = ("queryA", "compactA")
CHASE = ("rankPath", "retainRows", "relay1", "admitField", "memoField", "timelineA")
ARBITER = ("walkPriority",)
# Lines removed from the selected plan. The arbiter needs both paths.
ARMS = {
    "both": (),
    "tree": CHASE + ARBITER,
    "chase": TREE + ARBITER,
    "neither": TREE + CHASE + ARBITER,
}
PARTS = ("other", "a", "c", "root", "child")
OUTCOMES = ("issued", "filled", "used", "late", "unused")
# One short input per mechanism for the first comparison with the old binary.
PROBE = ("key_new4", "radix4", "tree_confirm", "walk64", "bucket_test", "index1", "stride")
# Counters that must also match the committed run of the same plan.
SAME = ("rob_pending", "dram_bytes", "issued_btu", "used_btu", "late_btu", "stats_instructions")


def plan(seed, arm):
    return RAW / f"plans/{seed}/{arm}.txt"


def build():
    level = choice()
    rows = []
    for s in SEEDS:
        source = config(s, level)
        ref, = [r for r in read(TIMELINE / "priority_plans.csv")
                if int(r["seed"]) == s and int(r["threshold"]) == level]
        assert online.digest(source) == ref["sha256"]
        lines = source.read_text().splitlines()
        words = [x.split()[0] for x in lines]
        # Every line after the first belongs to exactly one owner.
        assert words[0] == "joint1" and sorted(words[1:]) == sorted(TREE + CHASE + ARBITER)
        for arm, drop in ARMS.items():
            f = plan(s, arm)
            f.parent.mkdir(parents=True, exist_ok=True)
            kept = [x for x in lines if x.split()[0] not in drop]
            f.write_text("".join(x + "\n" for x in kept))
            rows.append(dict(arm=arm, seed=s, source=ref["sha256"], sha256=online.digest(f),
                             lines=len(kept), removed=" ".join(drop)))
        assert online.digest(plan(s, "both")) == ref["sha256"]
    write(OUT / "plans.csv", rows)


def committed():
    rows = read(TIMELINE / "priority_live.csv")
    table = {(r["name"], int(r["seed"])): r for r in rows}
    assert len(table) == len(rows) == len(TEST) * len(SEEDS)
    return table


def audit(r, arm):
    def get(k):
        return r.get("learned_" + k, 0)

    assert get("a_sent") + get("c_sent") == get("local_sent")
    assert get("use_a") + get("use_c") == get("use_local")
    assert get("macs") == sum(get("mac_" + k) for k in ("indicator", "a", "b", "c"))
    assert get("mac_a") == get("query_field_macs") + get("cmp_macs")
    for level in (2, 3):
        for k in OUTCOMES:
            parts = [r[f"part_{k}_{p}_l{level}"] for p in PARTS]
            assert sum(parts) == r[f"{k}_btu_l{level}"], (k, level)
            # Every local request comes from A or C in these plans.
            assert parts[0] == 0, (k, level)
        assert r[f"part_issued_a_l{level}"] + r[f"part_issued_c_l{level}"] == r[f"ml_local_l{level}"]
        assert r[f"part_issued_root_l{level}"] == r[f"ml_roots_l{level}"]
        assert r[f"part_issued_child_l{level}"] == r[f"ml_children_l{level}"]
    idle = {"tree": ("c",), "chase": ("a",), "neither": ("a", "c"), "both": ()}[arm]
    for p in idle:
        assert not get(p + "_sent") and not get("mac_" + p) and not get("use_" + p), p
        assert not any(r[f"part_{k}_{p}_l{level}"] for k in OUTCOMES for level in (2, 3)), p
    if "a" in idle:
        assert not get("query_keys") and not get("query_gate_macs") and not get("cmp_nodes")
    if "c" in idle:
        assert not get("jump_lookups") and not get("jump_gate_macs")
        assert not get("relay_queries") and not get("tl_lookups")


def simulate(name, seed, arm, summary=False):
    cfg = plan(seed, arm)
    spec, = [r for r in read(OUT / "plans.csv") if r["arm"] == arm and int(r["seed"]) == seed]
    w = WINDOWS[name]
    job = online.request(w, arm, *length(w), cfg.parent)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd", hold="observe")
    assert spec["sha256"] == job["sha256"][str(cfg)]
    r = online.run(job, TAG, summary)
    r.update(name=name, seed=seed, model_sha256=spec["sha256"])
    audit(r, arm)
    return r


def same(r, old):
    """The run with both paths against the committed run of the same plan."""
    assert r["model_sha256"] == old["model_sha256"] and r["window"] == old["window"]
    return r["cycles"] == float(old["cycles"]) and all(
        float(r[k]) == float(old[k]) for k in SAME)


def execute(tasks, limit):
    old = committed()
    changed = []
    with ThreadPoolExecutor(limit) as pool:
        for i, (key, r) in enumerate(paced(pool, simulate, tasks, limit), 1):
            name, seed, arm = key
            note = ""
            if arm == "both":
                note = "same as committed"
                if not same(r, old[name, seed]):
                    note = "DIFFERENT from committed " + old[name, seed]["cycles"]
                    changed.append(key)
            print(i, "/", len(tasks), *key, int(r["cycles"]), "cycles",
                  r.get("learned_a_sent", 0), "A", r.get("learned_c_sent", 0), "C", note, flush=True)
    if changed:
        raise SystemExit(f"{len(changed)} runs with both paths differ: {changed}")


def durations():
    cost = {}
    for r in read(TIMELINE / "priority_live.csv"):
        folder = ROOT / r["run"]
        cost[r["name"], int(r["seed"])] = ((folder / "complete.json").stat().st_mtime
                                           - (folder / "request.json").stat().st_mtime)
    return cost


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plans", "check", "all"))
    p.add_argument("--jobs", type=int, default=36)
    args = p.parse_args()
    setup()
    assert selected() and set(PROBE) <= set(TEST)
    build()
    if args.mode == "check":
        execute([(n, SEEDS[0], "both") for n in PROBE], args.jobs)
    if args.mode == "all":
        cost = durations()
        # Long simulations first. The order changes host time only.
        execute(sorted(product(TEST, SEEDS, ARMS), key=lambda t: -cost[t[:2]]), args.jobs)
