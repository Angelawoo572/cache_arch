"""Pair ROB-head observations by retired ordinal and reconcile elapsed cycles.

Every delta is learned minus D32, computed before combining training seeds.
The register links and wake strata come from Fast, so changes in issue order
cannot relabel a load. They describe observed dependencies, not saved cycles.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import NAMES, live, verify_mask
from brain_results import group, means
from group_trials import (
    OUT,
    PHASES,
    PREVIOUS,
    REFERENCE,
    SEEDS,
    STUDY,
    load,
    matrix,
    read,
    windows,
    write,
)
from list_results import exact
from route_coverage import COHORTS, timing

ARMS = tuple(a for a in PHASES["head"] if a not in REFERENCE)
KEYS = {
    "budget": [],
    "cohorts": ["cohort"],
    "transitions": ["d32", "ml"],
    "chain": ["cohort", "wake", "downstream"],
    "lines": ["width_class", "cohort"],
    "sites": ["consumer"],
    "pairs": ["producer", "consumer"],
}
# All except the raw wait proxy count whole CPU cycles or loads.
METRICS = ("preissue", "pending", "returned", "overlap", "wait", "data_pending", "timely")
PC_METRICS = ("pending", "wait", "timely", "parents", "direct", "same_parent")
# The measured interval is half-open. A tick with both a commit and
# a subsequent stall callback belongs only to the commit term.
PARTS = ("commit", "preissue", "pending", "returned", "nonload", "orphan", "other")


def observe(row, ref):
    n = len(ref)
    assert int(row["load_commits"]) == int(row["rob_loads"]) == n
    p = STUDY / row["run"] / "m5out/rob_head.bin"
    assert p.stat().st_size == 32 * n, p
    data = np.memmap(p, mode="r", dtype="<u4", shape=(n, 8))
    pre, pending, returned, overlap, parent, depth, slack, flags = np.ascontiguousarray(data.T)
    assert not (flags > 15).any()
    assert not ((pending != 0) & ((flags & 4) == 0)).any()
    assert not ((returned != 0) & ((flags & 3) == 0)).any()
    # Parent is one-based. A nonzero value must precede this load.
    assert (parent <= np.arange(n, dtype="u4")).all()
    assert np.array_equal(parent != 0, depth != 0)
    assert not ((parent == 0) & (slack != 0)).any()
    checks = {
        "preissue": pre.sum(),
        "pending": pending.sum(),
        "returned": returned.sum(),
        "overlap": overlap.sum(),
        "parents": np.count_nonzero(parent),
        "direct": np.count_nonzero(depth == 1),
        "wake": np.count_nonzero(flags & 8),
        "slack_clipped": np.count_nonzero(slack == np.iinfo("u4").max),
    }
    for k, count in checks.items():
        assert int(row["rob_" + k]) == int(count), (p, k)

    y = live(row, ref)  # validates the entire PC and VA stream
    wait = timing(row, ref)
    values = {
        "preissue": pre,
        "pending": pending,
        "returned": returned,
        "overlap": overlap,
        "wait": wait,
        "data_pending": pending * ((flags & 1) != 0),
        "timely": y == 0,
    }
    totals = {k: int(x.sum()) for k, x in values.items()}
    # Weighted bincount below uses doubles. All nonnegative tick sums
    # remain exactly representable through the last per-window addition.
    assert max(totals.values()) < 2**53
    cycles, remainder = divmod(int(row["online_ticks"]), int(row["period"]))
    assert not remainder and cycles == float(row["cycles"])
    totals.update(
        cycles=cycles,
        wait_roi=int(row["load_wait_roi_ticks"]),
        commit=int(row["rob_commit_cycles"]),
        zero=int(row["rob_zero"]),
        nonload=int(row["rob_nonload"]),
        orphan=int(row["rob_orphan"]),
    )
    totals["other"] = cycles - totals["commit"] - totals["zero"]
    assert totals["other"] >= 0 and sum(totals[k] for k in PARTS) == cycles
    return {
        "y": y,
        "values": values,
        "totals": totals,
        "parent": parent,
        "depth": depth,
        "flags": flags,
    }


def paired(fast, d32, ml):
    """Keep the individual readings as well as paired changes."""
    result = {}
    for prefix, item in (("fast_", fast), ("d32_", d32), ("", ml)):
        for k, x in item.items():
            result[prefix + k] = x
        if "preissue" in item:
            result[prefix + "head"] = item["preissue"] + item["pending"] + item["returned"]
    for k in ml:
        result["delta_" + k] = ml[k] - d32[k]
    if "preissue" in ml:
        result["delta_head"] = result["head"] - result["d32_head"]
    return result


def bins(ids, count, weights=None):
    return np.bincount(ids, weights=weights, minlength=count).astype("i8", copy=False)


def groups(ids, n, fields, events):
    # The first column uses the same denominator in all three executions.
    rows = [bins(ids, n)]
    for values in events:
        rows.extend(bins(ids, n, values[k]) for k in fields)
    return np.column_stack(rows)


def unpack(row, fields=METRICS):
    chunks = row[1:].reshape(3, len(fields))
    metrics = [dict(zip(fields, map(int, chunk), strict=True)) for chunk in chunks]
    return {"loads": int(row[0]), **paired(*metrics)}


def cells(result, key, fast, d32, ml, gap, chain):
    # One joint histogram preserves subsets and reversals exactly. The
    # seventeenth bucket contains the complement of the Fast gaps.
    both = np.where(gap, 4 * d32["y"] + ml["y"], 16)
    ids = (4 * both + chain).astype(np.intp)
    table = groups(ids, 68, METRICS, [run["values"] for run in (fast, d32, ml)])
    table = table.reshape(17, 4, -1)
    overall = unpack(table.sum(axis=(0, 1)))
    budget = paired(fast["totals"], d32["totals"], ml["totals"])
    assert all(v == budget[k] for k, v in overall.items() if k != "loads")
    assert sum(budget["delta_" + k] for k in PARTS) == budget["delta_cycles"]
    result["budget"].append(dict(**key, loads=overall["loads"], **budget))
    cohorts = np.zeros((len(COHORTS), 4, table.shape[-1]), dtype="i8")
    cohorts[4] = table[16]
    for i, block in enumerate(table[:16]):
        d, a = divmod(i, 4)
        cohorts[2 * (d == 0) + (a == 0)] += block
        result["transitions"].append(
            dict(**key, d32=NAMES[d], ml=NAMES[a], **unpack(block.sum(axis=0)))
        )
    assert cohorts[:4, :, 0].sum() == np.count_nonzero(gap)
    assert np.array_equal(cohorts.sum(axis=0), table.sum(axis=0))
    for label, block in zip(COHORTS, cohorts, strict=True):
        result["cohorts"].append(dict(**key, cohort=label, **unpack(block.sum(axis=0))))
        for code, row in enumerate(block):
            result["chain"].append(
                dict(**key, cohort=label, wake=code // 2, downstream=code % 2, **unpack(row))
            )


def line_classes(result, key, fast, d32, ml, gap, width_class):
    groups_per_line = len(COHORTS)
    kind = np.where(gap, 2 * (d32["y"] == 0) + (ml["y"] == 0), 4)
    rows = groups(
        groups_per_line * width_class + kind,
        3 * groups_per_line,
        METRICS,
        [run["values"] for run in (fast, d32, ml)],
    )
    assert rows[:, 0].sum() == len(gap)
    for n, row in enumerate(rows):
        width, label = divmod(n, groups_per_line)
        result["lines"].append(
            dict(
                **key,
                width_class=("single", "split", "unknown")[width],
                cohort=COHORTS[label],
                **unpack(row),
            )
        )


def pc_groups(ref, gap, fast):
    """Group consumers by PC and each Fast link by producer and consumer PC."""
    parent = fast["parent"][gap]
    incoming = parent != 0
    consumer, site = np.unique(ref[:, 0][gap], return_inverse=True)
    site = site.reshape(-1)
    producer, src = np.unique(ref[parent[incoming] - 1, 0], return_inverse=True)
    nprod = len(producer)
    unique, pair = np.unique(site[incoming] * nprod + src.reshape(-1), return_inverse=True)
    labels = [{"consumer": hex(c)} for c in consumer]
    edges = []
    for code in unique:
        c, p = divmod(code, nprod)
        edges.append({"producer": hex(producer[p]), "consumer": hex(consumer[c])})
    return [
        ("sites", site, labels, slice(None)),
        ("pairs", pair.reshape(-1), edges, incoming),
    ]


def site_events(run, gap, ref_parent):
    values = {k: run["values"][k][gap] for k in ("pending", "wait", "timely")}
    parent = run["parent"][gap]
    return dict(
        **values,
        parents=parent != 0,
        direct=run["depth"][gap] == 1,
        same_parent=(parent != 0) & (parent == ref_parent),
    )


def sites(result, key, definitions, events):
    for name, ids, labels, keep in definitions:
        values = [{k: v[keep] for k, v in run.items()} for run in events]
        rows = groups(ids, len(labels), PC_METRICS, values)
        assert rows[:, 0].sum() == len(ids)
        for row, keys in zip(rows, labels, strict=True):
            result[name].append(dict(**key, **keys, **unpack(row, PC_METRICS)))


def window(index, w):
    base = index["fast", "0", w]
    ref = source(w, int(base["load_commits"]))
    fast, d32 = (observe(index[a, "0", w], ref) for a in REFERENCE)
    archive = np.fromfile(DATA / (w + ".u8"), "u1")
    original = verify_mask(ref[:, 9], d32["y"])
    assert np.array_equal(fast["y"], archive & 3)
    assert np.array_equal(original, (archive & 32) != 0)
    gap = original & ((fast["y"] == 1) | (fast["y"] == 2))
    # Wake can reflect speculative use. Downstream requires a later retired
    # load linked through the latest observed writer path in Fast. A producer
    # with multiple consumers contributes once, regardless of fanout.
    downstream = np.zeros(len(ref) + 1, dtype="u1")
    downstream[fast["parent"]] = 1
    chain = (fast["flags"] >> 3).astype("u1") * 2 + downstream[1:]
    width_class = np.where(ref[:, 4] == 0, 2, ((ref[:, 1] & 63) + ref[:, 4]) > 64)
    definitions = pc_groups(ref, gap, fast)
    parent = fast["parent"][gap]
    references = [site_events(r, gap, parent) for r in (fast, d32)]
    result = {k: [] for k in KEYS}
    for s in SEEDS:
        for arm in ARMS:
            row = index[arm, str(s), w]
            ml = observe(row, ref)
            key = {"scope": w, "arm": arm, "seed": s}
            cells(result, key, fast, d32, ml, gap, chain)
            line_classes(result, key, fast, d32, ml, gap, width_class)
            sites(result, key, definitions, [*references, site_events(ml, gap, parent)])
            del ml
    print("ROB", w, len(ref), int(gap.sum()), flush=True)
    return result


def audit(budget, cohorts, period):
    """Distinguish reproduction of the published totals from a new measurement."""
    previous = {}
    for name, stem in (("adaptive", "selected"), ("fixed", "completion")):
        for r in read(PREVIOUS / f"{stem}_wait_by_seed.csv"):
            if r["cohort"] == "neither":
                previous[name, r["scope"], int(r["seed"])] = r
    arms = {
        load(phase + ".json")["overall"]: arm
        for phase, arm in (("advance", "fixed"), ("adaptive", "adaptive"))
    }
    archived = {
        (arms[r["arm"]], r["scope"], int(r["seed"])): r
        for r in read(PREVIOUS / "adaptive_seeds.csv")
        if r["arm"] in arms
    }
    keys = ("arm", "scope", "seed")
    neither = {tuple(r[k] for k in keys): r for r in cohorts if r["cohort"] == "neither"}
    for b in budget:
        k = tuple(b[x] for x in keys)
        old, prior, now = previous[k], archived[k], neither[k]
        yield dict(
            zip(keys, k, strict=True),
            neither_loads_diff=now["loads"] - int(old["loads"]),
            neither_wait_ticks_diff=now["delta_wait"] - round(period * float(old["vs_d32_cycles"])),
            cycles_diff=b["delta_cycles"] - int(float(prior["cycles_vs_conventional"])),
            wait_roi_ticks_diff=b["delta_wait_roi"]
            - round(period * float(prior["wait_vs_conventional"])),
        )


def aggregate(name, rows):
    keys = ["scope", "arm", *KEYS[name]]
    fields = [k for k in rows[0] if k not in keys and k != "seed"]
    # Different programs can share a PC. Never pool PC labels across windows.
    if name not in ("sites", "pairs"):
        for key, part in group(rows, "arm", "seed", *KEYS[name]).items():
            assert len(part) == len(windows())
            rows.append(
                dict(
                    scope="all",
                    arm=key[0],
                    seed=key[1],
                    **dict(zip(KEYS[name], key[2:], strict=True)),
                    **{k: sum(r[k] for r in part) for k in fields},
                )
            )
    return keys, fields


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    index = exact(read(OUT / "head.csv"))
    assert set(index) == {(a, str(s), w) for a, s, w in matrix("head")}
    (period,) = {int(r["period"]) for r in index.values()}
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = list(pool.map(partial(window, index), windows()))
    data = {k: [row for part in parts for row in part[k]] for k in KEYS}
    columns = {k: aggregate(k, rows) for k, rows in data.items()}
    write(OUT / "rob_match.csv", list(audit(data["budget"], data["cohorts"], period)))
    for name, rows in data.items():
        keys, fields = columns[name]
        # Convert only the two timestamp proxies. Head samples are cycles already.
        for row in rows:
            for k in fields:
                if k.endswith(("_wait", "_wait_roi")) or k in ("wait", "wait_roi"):
                    row[k] /= period
        averaged = list(means(rows, keys, fields))
        assert all(r["seeds"] == len(SEEDS) for r in averaged)
        if name in ("sites", "pairs"):
            averaged.sort(key=lambda r: (r["scope"], r["arm"], -r["fast_pending"], -r["loads"]))
        write(OUT / f"rob_{name}_by_seed.csv", rows)
        write(OUT / f"rob_{name}.csv", averaged)


if __name__ == "__main__":
    main()
