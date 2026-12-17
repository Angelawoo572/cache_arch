"""Can one retired producer supply two exact consumer addresses?

The groups are descriptive and use Fast only. Never use the same samples to fit
the address transform and to count shared dynamic elements.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import means
from group_results import index
from group_trials import OUT, SEEDS, STUDY, read, windows, write


def forms():
    line = re.search(r"int Forms\[\]=\{(.*?)\};", (STUDY / "analysis/typed_b.hh").read_text())
    return tuple(map(int, line[1].split(",")))


def offsets(x, shift):
    return x << shift if shift >= 0 else (x >> (-shift)) << (-shift - 3)


def fit(values, targets):
    best = None
    for shift in forms():
        bases, counts = np.unique(targets - offsets(values, shift), return_counts=True)
        k = counts.argmax()
        if best is None or counts[k] > best[0]:
            best = (int(counts[k]), shift, bases[k])
    return best


def projection(ref, ids, parent, split):
    p = parent[ids] - 1
    width = ref[p, 4]
    valid = width > 0
    field = ref[p, 3] & ((np.uint64(1) << (8 * width)) - np.uint64(1))
    target = ref[ids, 1]
    train = valid & (p < split)
    test = valid & (p >= split)
    matched = np.zeros(len(ids), dtype=bool)
    score, shift, base = 0, "", ""
    if train.any():
        score, shift, base = fit(field[train], target[train])
        matched = test & (base + offsets(field, shift) == target)
        base = hex(int(base))
    unique, first = np.unique(p[matched], return_index=True)
    rows = ids[matched][first]
    return (
        {
            "links": len(p),
            "train": int(train.sum()),
            "train_hits": score,
            "shift": shift,
            "base": base,
            "test": int(test.sum()),
            "hits": int(matched.sum()),
            "distinct": len(unique),
        },
        unique,
        rows,
    )


def window(data, pairs, w):
    fast = data["fast", "0", w]
    n = int(fast["load_commits"])
    ref = source(w, n)
    folder = STUDY / fast["run"] / "m5out"
    rob = np.memmap(folder / "rob_head.bin", dtype="<u4", mode="r").reshape(n, 8)
    demand = np.memmap(folder / "demands.bin", dtype="<u8", mode="r").reshape(n, 2)
    parent = rob[:, 4]
    flags = np.fromfile(DATA / (w + ".u8"), "u1")
    gap = ((flags & 32) != 0) & np.isin(flags & 3, [1, 2])

    # Pick the producer with the most pending cycles across its two most
    # expensive distinct consumers. Include a single site for one-edge windows.
    by_source = {}
    for r in pairs:
        if r["scope"] == w and r["arm"] == "fixed":
            by_source.setdefault(r["producer"], []).append(r)
    assert by_source
    ranked = [
        sorted(v, key=lambda r: (-float(r["fast_pending"]), r["consumer"]))[:2]
        for v in by_source.values()
    ]
    top = sorted(
        ranked, key=lambda v: (-sum(float(r["fast_pending"]) for r in v), v[0]["producer"])
    )[0]
    producer = top[0]["producer"]
    from_p = np.zeros(n, dtype=bool)
    from_p[parent > 0] = ref[parent[parent > 0] - 1, 0] == int(producer, 16)
    tests = []
    profiles = []
    for edge in top:
        pc = edge["consumer"]
        ids = np.flatnonzero(from_p & (ref[:, 0] == int(pc, 16)))
        assert int(gap[ids].sum()) == int(float(edge["loads"]))
        scores, p, q = projection(ref, ids, parent, n // 2)
        profiles.append(
            dict(
                window=w,
                producer=producer,
                consumer=pc,
                fast_pending=int(float(edge["fast_pending"])),
                **scores,
                gaps=int(gap[q].sum()),
            )
        )
        tests.append((p, q))
    if len(tests) == 1:
        return profiles, []

    (left, x), (right, y) = tests
    common, li, ri = np.intersect1d(left, right, assume_unique=True, return_indices=True)
    u, v = x[li], y[ri]
    both = gap[u] & gap[v]
    assert np.all(parent[u] == parent[v])
    us, vs = u[both], v[both]
    a, b = (demand[q, 0].astype("i8") for q in (us, vs))
    ok = (a != 0) & (b != 0)
    sep = (b[ok] - a[ok]) / int(fast["period"])
    shared = {
        "window": w,
        "producer": producer,
        "left": top[0]["consumer"],
        "right": top[1]["consumer"],
        "common": len(common),
        "left_gap_only": int((gap[u] & ~gap[v]).sum()),
        "right_gap_only": int((gap[v] & ~gap[u]).sum()),
        "both_gaps": len(us),
        "timing_samples": len(sep),
        "same_tick": int((sep == 0).sum()),
        "left_first": int((sep > 0).sum()),
        "right_first": int((sep < 0).sum()),
        "median_abs_cycles": float(np.median(abs(sep))) if len(sep) else "",
        "p90_abs_cycles": float(np.percentile(abs(sep), 90)) if len(sep) else "",
    }
    joint = []
    for arm in ("conventional", "fixed", "adaptive"):
        for s in [0] if arm == "conventional" else SEEDS:
            row = data[arm, str(s), w]
            status = live(row, ref)
            r = np.memmap(STUDY / row["run"] / "m5out/rob_head.bin", dtype="<u4", mode="r").reshape(
                n, 8
            )
            k = (status[us] == 0).astype("u1") + 2 * (status[vs] == 0)
            neither, l, right_only, together = map(int, np.bincount(k, minlength=4))
            assert neither + l + right_only + together == len(us)
            joint.append(
                dict(
                    **shared,
                    arm=arm,
                    seed=s,
                    neither=neither,
                    left_only=l,
                    right_only=right_only,
                    both_timely=together,
                    left_pending=int(r[us, 1].sum()),
                    right_pending=int(r[vs, 1].sum()),
                )
            )
    return profiles, joint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    data = index(["head"])
    pairs = read(OUT / "rob_pairs.csv")
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(partial(window, data, pairs), windows()))
    write(OUT / "field_projection.csv", [r for profiles, _ in results for r in profiles])
    joint = [r for _, rows in results for r in rows]
    keys = list(joint[0])
    i = keys.index("seed")
    write(OUT / "fanout_by_seed.csv", joint)
    write(OUT / "fanout.csv", list(means(joint, keys[:i], keys[i + 1 :])))


if __name__ == "__main__":
    main()
