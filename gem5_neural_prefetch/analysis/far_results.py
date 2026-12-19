"""What does C gain from far checkpoints? Pair its runs with the committed arms.

runs.csv holds one row per gem5 run of sim/far_live.py. The reference arms are
the committed runs of the split stage: `both` is the complete system and
`tree` is the same system without C. An IPC effect takes the geometric mean
over inputs within a fit, then over fits. Counts are means per fit. An arm is
compared on the fits it was run with. The column gem5 names the simulator
image of a run. Only runs of the image that ran the main arm are used.
Earlier images were development steps.

paths.csv splits the IPC of the selected plan into three steps: B added to
Fast, A added to that, and C added to both.

    python -B analysis/far_results.py
"""
from statistics import geometric_mean, mean

from far_live import OUT, spec
from split_live import OUT as SPLIT, TEST, read, write
from tline_paired import group

MAIN = "far8_512_640_32_31_1"
# The plan selected after this stage: checkpoints in C, no timeline.
SELECTED = "far8_512_640_32_31_1_nt"
COUNTS = ("issued_c_l2", "used_c_l2", "late_c_l2", "unused_c_l2", "far_hits", "far_started",
          "walk_finished", "walk_reads", "walk_waits", "walk_unwatched", "l2_miss_loads",
          "load_commits", "dram_bytes")


def effect(rows, new, old):
    """IPC of `new` over `old` in percent, from whole executions."""
    fits = sorted({r["seed"] for r in rows})
    return 100 * (geometric_mean(
        geometric_mean(float(r[old]) / float(r[new]) for r in rows if r["seed"] == s)
        for s in fits) - 1)


def summary(rows, label, arm):
    fits = len({r["seed"] for r in rows})
    out = dict(group=label, arm=arm, inputs=len({r["name"] for r in rows}), fits=fits,
               ipc_vs_committed_pct=effect(rows, "cycles", "committed_cycles"),
               ipc_vs_a_only_pct=effect(rows, "cycles", "tree_cycles"),
               ipc_vs_fast_pct=effect(rows, "cycles", "fast_cycles"),
               committed_vs_fast_pct=effect(rows, "committed_cycles", "fast_cycles"),
               a_only_vs_fast_pct=effect(rows, "tree_cycles", "fast_cycles"),
               cycles=mean(float(r["cycles"]) for r in rows),
               committed_cycles=mean(float(r["committed_cycles"]) for r in rows))
    for k in COUNTS:
        out[k] = sum(float(r.get(k) or 0) for r in rows) / fits
    for k in ("dram_bytes", "c_issued", "c_used", "c_late"):
        out["committed_" + k] = sum(float(r["committed_" + k]) for r in rows) / fits
    out["in_service_l2_max"] = max(float(r.get("in_service_l2_max") or 0) for r in rows)
    return out


def storage(arm):
    """Packed bytes of one plan, counted as the relay and timeline stages count.

    A row rounds up to whole bytes. A watch is 23 bytes as in relay/methods.md.
    """
    (slots, _, _, _, lines), _, timeline = spec(arm)
    size = lambda bits: (bits + 7) // 8
    # Address of the first load, PC tag, stamp, count, stability, 18-bit lines.
    row = 48 + 16 + 32 + 4 + 2 + 18 * lines
    # A row being filled, its slot, the visits seen so far and two flags.
    recorder = row + (slots - 1).bit_length() + 13 + 2
    added = [
        ("Checkpoint rows", slots * size(row)),
        ("Four recorders", 4 * size(recorder)),
        ("24 more watches and a far bit in all 32", 24 * 23 + 4),
        ("Three recent words, last line and tile counter", size(3 * 64 + 48 + 2 + 12 + 1)),
        ("Far bit and walk flag in 112 job records", size(2 * 112)),
    ]
    before = {(r["part"], r["component"]): int(r["bytes"]) for r in read(SPLIT / "hardware.csv")}
    old = before["C", "Total"]
    dropped = 0 if timeline else before["C", "Timeline table and encoder"]
    arbiter = 0 if timeline else before["Arbiter", "Total"]
    new = sum(b for _, b in added)
    rows = [dict(arm=arm, component=c, bytes=b) for c, b in added]
    rows += [
        dict(arm=arm, component="Added to C", bytes=new),
        dict(arm=arm, component="Timeline and arbiter removed", bytes=dropped + arbiter),
        dict(arm=arm, component="C before", bytes=old),
        dict(arm=arm, component="C after", bytes=old + new - dropped),
        dict(arm=arm, component="Above Fast before", bytes=before["All", "Above Fast"]),
        dict(arm=arm, component="Above Fast after",
             bytes=before["All", "Above Fast"] + new - dropped - arbiter),
    ]
    return rows


def steps(rows, label, level):
    """IPC each path adds in percent: B to Fast, A to Fast and B, C to all three."""
    return dict(level=level, group=label, family=group(rows[0]) if level == "input" else label,
                inputs=len({r["name"] for r in rows}), fits=len({r["seed"] for r in rows}),
                b_over_fast_pct=effect(rows, "b_cycles", "fast_cycles"),
                a_over_b_pct=effect(rows, "tree_cycles", "b_cycles"),
                c_over_a_b_pct=effect(rows, "cycles", "tree_cycles"),
                all_over_fast_pct=effect(rows, "cycles", "fast_cycles"))


def main():
    ref = {(r["name"], r["seed"], r["arm"]): r for r in read(SPLIT / "live.csv")}
    table = [r for r in read(OUT / "runs.csv")
             if r["name"] in TEST and r["arm"] not in ("base", "quiet")]
    used, = {r["gem5"] for r in table if r["arm"] == MAIN}
    rows = []
    for r in table:
        if r["gem5"] != used:
            continue
        key = r["name"], r["seed"]
        both, tree = ref[key + ("both",)], ref[key + ("tree",)]
        rows.append(dict(r, family=both["family"], description=both["description"],
                         committed_cycles=both["cycles"], tree_cycles=tree["cycles"],
                         b_cycles=ref[key + ("neither",)]["cycles"],
                         fast_cycles=both["fast_cycles"], committed_dram_bytes=both["dram_bytes"],
                         committed_c_issued=both["c_issued"], committed_c_used=both["c_used"],
                         committed_c_late=both["c_late"]))
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    inputs, groups = [], []
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]
        for n in TEST:
            part = [r for r in mine if r["name"] == n]
            if part:
                inputs.append(dict(summary(part, n, arm), family=part[0]["family"],
                                   description=part[0]["description"], gem5=used))
        # A group needs every one of the 35 inputs on the same fits.
        fits = {s for s in {r["seed"] for r in mine}
                if {r["name"] for r in mine if r["seed"] == s} == set(TEST)}
        full = [r for r in mine if r["seed"] in fits]
        if not full:
            continue
        sets = {}
        for r in full:
            sets.setdefault(group(r), []).append(r)
        sets["All"] = full
        groups += [dict(summary(v, k, arm), gem5=used) for k, v in sets.items()]
    write(OUT / "inputs.csv", inputs)
    write(OUT / "groups.csv", groups)
    write(OUT / "hardware.csv", [r for arm in arms for r in storage(arm)])
    mine = [r for r in rows if r["arm"] == SELECTED]
    assert {r["name"] for r in mine} == set(TEST) and len(mine) == 5 * len(TEST)
    sets = {}
    for r in mine:
        sets.setdefault(group(r), []).append(r)
    paths = [steps([r for r in mine if r["name"] == n], n, "input") for n in TEST]
    paths += [steps(v, k, "group") for k, v in sets.items()] + [steps(mine, "All", "group")]
    write(OUT / "paths.csv", paths)
    print("simulator image", used, len(rows), "runs", flush=True)
    for r in groups:
        print(r["arm"], r["group"], r["inputs"], "inputs", r["fits"], "fits",
              "vs committed %+.3f%%" % r["ipc_vs_committed_pct"],
              "vs A only %+.3f%%" % r["ipc_vs_a_only_pct"],
              "over Fast %+.2f%% (committed %+.2f%%, A only %+.2f%%)" % (
                  r["ipc_vs_fast_pct"], r["committed_vs_fast_pct"], r["a_only_vs_fast_pct"]),
              flush=True)
    for r in storage(MAIN):
        print(r["component"], r["bytes"], "bytes", flush=True)


if __name__ == "__main__":
    main()
