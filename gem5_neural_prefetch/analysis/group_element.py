"""Validate past index hypotheses against every concrete byte address.

Register timing can identify a late base pointer as the controlling operand.
Here we check the index operand separately, without selecting on the ROB link.
"""

from collections import defaultdict

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import means
from group_trials import OUT, ROOT, SEEDS, STUDY, read, windows, write
from list_results import exact


def relationships():
    # Previously recorded typed edges only. The two highest-ranked
    # scaled consumers of one producer share an element in this check.
    candidates = defaultdict(list)
    for r in read(ROOT / "fanout/site.csv"):
        if int(r["seed"]) == SEEDS[0] and int(r["shift"]) > 0:
            candidates[r["window"], r["producer_pc"]].append(r)
    for w in windows():
        choices = []
        for (window, p), items in candidates.items():
            if w != window:
                continue
            unique = {}
            for r in sorted(items, key=lambda x: int(x["rank"])):
                unique.setdefault(r["consumer_pc"], r)
            choices.append(list(unique.values())[:2])
        if choices:
            yield w, min(choices, key=lambda a: int(a[0]["rank"]))


def timing(delta):
    return {
        "count": len(delta),
        "before": int((delta < 0).sum()),
        "p10": float(np.percentile(delta, 10)) if len(delta) else "",
        "p50": float(np.percentile(delta, 50)) if len(delta) else "",
        "p90": float(np.percentile(delta, 90)) if len(delta) else "",
    }


def analyze(data, w, edges):
    base = data["fast", "0", w]
    p = edges[0]["producer_pc"]
    flags = np.fromfile(DATA / (w + ".u8"), "u1")
    gap = ((flags & 32) > 0) & np.isin(flags & 3, [1, 2])
    ref = source(w, len(flags))
    period = int(base["period"])
    roots = np.flatnonzero(ref[:, 0] == int(p, 16))
    rob = np.memmap(STUDY / base["run"] / "m5out/rob_head.bin", "<u4", "r").reshape(-1, 8)
    assert len(roots) > 0 and len(rob) == len(ref)
    records = []
    use = []
    for r in edges:
        consumer = r["consumer_pc"]
        ids = np.flatnonzero(ref[:, 0] == int(consumer, 16))
        idx = np.searchsorted(roots, ids) - 1
        row = roots[idx]
        width = ref[row, 4]
        field = ref[row, 3] & ((np.uint64(1) << (8 * width)) - np.uint64(1))
        target = int(r["base"], 16) + (field << int(r["shift"]))
        good = (idx >= 0) & (width > 0) & (target == ref[ids, 1])
        anchors, j = np.unique(row[good], return_index=True)
        dest = ids[good][j]
        use.append((anchors, dest))
        keep = (ref[anchors, 5] > 0) & (ref[anchors, 7] > 0) & (ref[dest, 5] > 0)
        return_tick = (ref[anchors, 5] + ref[anchors, 7]).astype("i8")
        delta = (ref[dest, 5].astype("i8") - return_tick) / period
        slack = delta - ref[dest, 7] / period
        selected = keep & gap[dest] & (ref[dest, 7] > 0)
        records.append(
            dict(
                window=w,
                producer=p,
                consumer=consumer,
                base=r["base"],
                shift=r["shift"],
                roots=len(roots),
                consumer_loads=len(ids),
                exact=int(good.sum()),
                matching_roots=len(dest),
                latest_writer=int((rob[dest, 4] == (anchors + 1)).sum()),
                gaps=int(gap[dest].sum()),
                pending=int(rob[dest, 1][gap[dest]].sum()),
                **{"issue_after_value_" + k: v for k, v in timing(delta[selected]).items()},
                **{"lead_after_service_" + k: v for k, v in timing(slack[selected]).items()},
            )
        )
    if len(use) != 2:
        return records, []
    (u, x), (v, y) = use
    common, i, j = np.intersect1d(u, v, assume_unique=True, return_indices=True)
    a, b = x[i], y[j]
    assert len(common) <= len(roots)
    both = gap[a] & gap[b]
    valid = (ref[a, 5] > 0) & (ref[b, 5] > 0)
    offset = (ref[b, 5].astype("i8") - ref[a, 5].astype("i8")) / period
    info = dict(
        window=w,
        producer=p,
        left=edges[0]["consumer_pc"],
        right=edges[1]["consumer_pc"],
        roots=len(roots),
        common=len(common),
        left_alone=len(u) - len(common),
        right_alone=len(v) - len(common),
        both_gaps=int(both.sum()),
        left_gap_only=int((gap[a] & ~gap[b]).sum()),
        right_gap_only=int((gap[b] & ~gap[a]).sum()),
        right_first=int((offset[valid & both] < 0).sum()),
        simultaneous=int((offset[valid & both] == 0).sum()),
        left_first=int((offset[valid & both] > 0).sum()),
        **{
            "separation_" + k: v
            for k, v in timing(abs(offset[valid & both])).items()
            if k != "before"
        },
    )
    results = []
    for arm in ("conventional", "adaptive", "fixed"):
        for seed in [0] if arm == "conventional" else SEEDS:
            run = data[arm, str(seed), w]
            y = live(run, ref)
            code = (y[a[both]] == 0).astype("u1") + 2 * (y[b[both]] == 0)
            none, left, right, together = map(int, np.bincount(code, minlength=4))
            results.append(
                dict(
                    **info,
                    arm=arm,
                    seed=seed,
                    neither=none,
                    left_only=left,
                    right_only=right,
                    both_timely=together,
                )
            )
    return records, results


def main():
    idx = exact(read(OUT / "head.csv"))
    parts = [analyze(idx, w, e) for w, e in relationships()]
    write(OUT / "elements.csv", [r for x, _ in parts for r in x])
    rows = [r for _, y in parts for r in y]
    write(OUT / "shared_by_seed.csv", rows)
    split = list(rows[0]).index("seed")
    write(OUT / "shared.csv", list(means(rows, list(rows[0])[:split], list(rows[0])[split + 1 :])))


if __name__ == "__main__":
    main()
