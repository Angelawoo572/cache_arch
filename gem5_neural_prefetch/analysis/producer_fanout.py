"""How many consumers can one dynamic producer serve in the later Fast runs?

The ROB log identifies the latest register writer along one dependency chain.
It can miss the index when a base pointer arrived last. Check that observation
against exact byte addresses, then separately allow another preceding element.
An address match is evidence for a possible relation, not proof of dataflow.

Fit transforms on earlier executions only. Count each later consumer once per
view, including repeated demands for the same line. Pending is time spent at
the ROB head with zero retirement, not cycles an added lane would save.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_coverage import source
from brain_overlap import live
from group_fanout import fit, offsets
from group_trials import OUT as GROUPS
from group_trials import ROOT, SEEDS, STUDY, load, read, windows, write
from trace_io import read_trace

OUT = ROOT / "producer"


def policy():
    headers = {
        tuple(map(int, (ROOT / "b/models" / f"full_{s}.txt").read_text().split()[4:8]))
        for s in SEEDS
    }
    ((support, direct, _, bitmap),) = headers
    lock = load("advance.json")
    return support, (direct, int(lock["arms"][lock["overall"]]["scaled"]), bitmap)


def traces(row):
    n = int(row["load_commits"])
    ref = source(row["window"], n)
    folder = STUDY / row["run"] / "m5out"
    outcome = live(row, ref)  # Check every PC, VA and ordinal.
    rob = read_trace(folder / "rob_head.bin", "<u4").reshape(n, 8)
    assert int(rob[:, 1].sum()) == int(row["rob_pending"])
    assert (rob[:, 4] <= np.arange(n, dtype="u4")).all()
    assert np.array_equal(rob[:, 4] > 0, rob[:, 5] > 0)
    return ref, rob, outcome


def groups(keys):
    """Return sorted indices for every distinct tuple, including rare PC pairs."""
    order = np.lexsort(keys[::-1])
    if not len(order):
        return
    change = np.zeros(len(order) - 1, bool)
    for k in keys:
        a = k[order]
        change |= a[:-1] != a[1:]
    for ids in np.split(order, np.flatnonzero(change) + 1):
        yield tuple(int(k[ids[0]]) for k in keys), ids


def field(ref, ids, width):
    return ref[ids, 3] & np.uint64((1 << (8 * width)) - 1)


def discover(row, support, leads):
    """One transform per observed source PC, field width and consumer PC."""
    ref, rob, _ = traces(row)
    dest = np.flatnonzero(rob[:, 4])
    src = rob[dest, 4] - 1
    keys = ref[src, 0], ref[src, 4], ref[dest, 0]
    edges = []
    for (p, width, c), ids in groups(keys):
        if p == c or width not in (1, 2, 4, 8):
            continue
        x, y = field(ref, src[ids], width), ref[dest[ids], 1]
        hits, shift, base = fit(x, y)
        exact = base + offsets(x, shift) == y
        assert exact.sum() == hits
        fields = len(np.unique(x[exact]))
        lead = leads[2 if shift < 0 else int(shift > 0)]
        edges.append(
            {
                "early": row["window"],
                "producer": hex(p),
                "width": width,
                "consumer": hex(c),
                "shift": shift,
                "base": hex(int(base)),
                "lead": lead,
                "early_links": len(ids),
                "early_matches": hits,
                "early_values": fields,
                "supported": int(fields >= support),
            }
        )
    return edges


def match(ref, parent, edges):
    """Preserve exact observed parents. For missing ones try the newest match."""
    at = {pc: ids for (pc,), ids in groups((ref[:, 0],))}
    n = len(parent)
    direct = np.zeros(n, bool)
    owner = np.zeros(n, "u4")  # one-based retired ordinal, zero for no match
    lead = np.zeros(n, "u4")
    alternatives = np.zeros(n, "u4")
    for e in edges:
        p, c = int(e["producer"], 16), int(e["consumer"], 16)
        e.update(later_parents=0, parent_matches=0, preceding_matches=0)
        if not e["supported"] or p not in at or c not in at:
            continue
        roots, dest = at[p], at[c]
        width = e["width"]
        roots = roots[ref[roots, 4] == width]
        if not len(roots):
            continue

        def exact(ids, src):
            value = field(ref, src, width)
            va = np.uint64(int(e["base"], 16)) + offsets(value, e["shift"])
            return ids[ref[ids, 1] == va]

        ids = dest[parent[dest] != 0]
        src = parent[ids] - 1
        ids = ids[(ref[src, 0] == p) & (ref[src, 4] == width)]
        e["later_parents"] = len(ids)
        obs = exact(ids, parent[ids] - 1)
        e["parent_matches"] = len(obs)
        direct[obs] = True
        owner[obs] = parent[obs]
        lead[obs] = e["lead"]

        # This check can find an index obscured by a late base. Multiple PCs
        # may produce the same bytes. Never give two roots credit for one load.
        j = np.searchsorted(roots, dest) - 1
        ok = j >= 0
        ids, src = dest[ok], roots[j[ok]]
        value = field(ref, src, width)
        va = np.uint64(int(e["base"], 16)) + offsets(value, e["shift"])
        ok = ref[ids, 1] == va
        ids, src = ids[ok], src[ok] + 1
        e["preceding_matches"] = len(ids)
        alternatives[ids] += 1
        take = ~direct[ids] & (src > owner[ids])
        owner[ids[take]] = src[take]
        lead[ids[take]] = e["lead"]
    assert np.array_equal(owner[direct], parent[direct])
    assert (owner <= np.arange(n, dtype="u4")).all()
    return direct, owner, lead, alternatives


def starts(*keys):
    if not len(keys[0]):
        return np.empty(0, "i8")
    changed = np.zeros(len(keys[0]) - 1, bool)
    for k in keys:
        changed |= k[1:] != k[:-1]
    return np.r_[0, np.flatnonzero(changed) + 1]


def histogram(tag, pc, roots, target, pending):
    """Group by dynamic root first, then one distinct PC, byte or physical line."""
    order = np.lexsort((target, roots))
    r, t = roots[order], target[order]
    first = starts(r, t)
    counts = np.diff(np.r_[first, len(r)])
    costs = np.add.reduceat(pending[order], first, dtype="i8")
    r = r[first]
    begin = starts(r)
    degree = np.diff(np.r_[begin, len(r)])
    root = r[begin]
    loads = np.add.reduceat(counts, begin)
    wait = np.add.reduceat(costs, begin)
    assert int(loads.sum()) == len(roots) and int(wait.sum()) == int(pending.sum())

    # Hindsight: let two or four choices capture the most pending cycles for
    # each element. The remainder describes concentration, not timeliness.
    tail = {}
    for cap in (2, 4):
        rest = np.zeros(len(root), "i8")
        wide = np.flatnonzero(degree > cap)
        if len(wide):
            keep = np.repeat(degree > cap, degree)
            ranked = costs[keep][np.lexsort((-costs[keep], r[keep]))]
            start = degree[wide].cumsum() - degree[wide]
            best = sum(ranked[start + i] for i in range(cap))
            rest[wide] = wait[wide] - best
        tail[f"pending_beyond_{cap}"] = rest

    def row(i):
        return dict(
            roots=len(i),
            targets=int(degree[i].sum()),
            loads=int(loads[i].sum()),
            pending=int(wait[i].sum()),
            **{k: int(v[i].sum()) for k, v in tail.items()},
        )

    hist = []
    for k in range(6):
        batch = row(np.flatnonzero(np.minimum(degree, 5) == k))
        if not k:
            # Every measured load can be a root, including those with no use.
            batch["roots"] = len(pc) - len(root)
        hist.append(dict(**tag, degree=str(k) if k < 5 else "5+", **batch))
    assert sum(item["roots"] for item in hist) == len(pc)
    sites = []
    for (p,), ids in groups((pc[root],)):
        high = ids[degree[ids] > 2]
        sites.append(
            dict(
                **tag,
                producer=hex(p),
                max_degree=int(degree[ids].max()),
                active_roots=len(ids),
                **row(high),
            )
        )
    return hist, sites


def window(job):
    early, later = job
    support, leads = policy()
    edges = discover(early, support, leads)
    ref, rob, y = traces(later)
    w = later["window"]
    n = len(ref)
    pc = ref[:, 0].copy()
    folder = STUDY / later["run"] / "m5out"
    line = read_trace(folder / "demands.bin", "<u8").reshape(n, 2)[:, 1]
    assert not (line & 63).any()
    parent = rob[:, 4].copy()
    pending = rob[:, 1].copy()
    gap = ((ref[:, 9] & 32) != 0) & np.isin(y, [1, 2])
    direct, owner, lead, alternatives = match(ref, parent, edges)
    audit = {
        "window": w,
        "early": early["window"],
        "support": support,
        "loads": n,
        "gaps": int(gap.sum()),
        "pending": int(pending.sum()),
        "gap_pending": int(pending[gap].sum()),
        "observed": int(np.count_nonzero(parent)),
        "exact_parent": int(direct.sum()),
        "extra_matches": int(((owner > 0) & ~direct).sum()),
        "extra_ambiguous": int(((alternatives > 1) & ~direct).sum()),
        "early_edges": len(edges),
        "supported_edges": sum(e["supported"] for e in edges),
    }
    hist, sites = [], []

    def report(view, src, valid, distance="all"):
        for cohort, mask in (("all", valid), ("fast_gap", valid & gap)):
            ids = np.flatnonzero(mask)
            roots = src[ids] - 1
            assert (roots < ids).all()
            for unit, key in (("consumer_pc", pc), ("byte", ref[:, 1]), ("line", line)):
                tag = {
                    "window": w,
                    "evidence": view,
                    "lead": distance,
                    "cohort": cohort,
                    "unit": unit,
                }
                h, s = histogram(tag, pc, roots, key[ids], pending[ids])
                hist.extend(h)
                sites.extend(s)

    report("observed", parent, parent > 0)
    report("exact_parent", owner, direct)
    report("extended", owner, owner > 0)
    # A fixed-lead shared read can serve only siblings using the same distance.
    # Report each lead separately. Their zero-root counts overlap.
    for distance in sorted(set(leads)):
        report("extended", owner, lead == distance, distance)
    print(w, audit["observed"], audit["exact_parent"], audit["extra_matches"], flush=True)
    return hist, sites, [dict(window=w, **r) for r in edges], [audit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    def fast(phase):
        rows = [r for r in read(GROUPS / (phase + ".csv")) if r["arm"] == "fast"]
        assert len({r["window"] for r in rows}) == len(rows)
        return {r["window"]: r for r in rows}

    early, later = fast("early_rob"), fast("head")
    jobs = [(early[w.split("__")[0] + "__o0"], later[w]) for w in windows()]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(window, jobs))
    for i, suffix in enumerate(("", "_sites", "_edges", "_audit")):
        write(OUT / ("fanout" + suffix + ".csv"), [r for result in results for r in result[i]])


if __name__ == "__main__":
    main()
