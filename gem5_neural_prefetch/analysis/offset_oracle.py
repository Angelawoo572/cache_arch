"""Retrospective one-line assignment and per-load audit under the original saved slots.

Selection sees future demands only in this separate offline oracle. No instruction
identities enter prediction. Addresses for the two disassembly probes are used
only after matching and only for the named workload binary.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import DATA, DELTA, LATER, OUT, RAW, ROOT, WINDOWS, labels
from address_history import META
from frozen_indicator import digest
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

REPORT = ROOT / "measurement" / "feedback"
LOAD = np.dtype(
    [
        (k, "<u8")
        for k in [
            "pc",
            "va",
            "pa",
            "value",
            "bytes",
            "issue",
            "commit",
            "service",
            "stall",
            "flags",
        ]
    ]
)


def solve_splits(left, frags):
    """Select fragments only when every remaining fragment of the demand is booked."""
    rows, ri = np.unique(left, return_inverse=True)
    keys, ki = np.unique(frags, return_inverse=True)
    gids, gi = np.unique(keys // 2, return_inverse=True)
    n, m = len(left), len(gids)
    # A variable for each candidate edge and one per whole demand. Each
    # selected demand requires exactly one edge for each remaining fragment.
    edge = np.arange(n)
    ir = np.r_[ri, len(rows) + ki, len(rows) + np.arange(len(keys))]
    ic = np.r_[edge, edge, n + gi]
    data = np.r_[np.ones(2 * n), -np.ones(len(keys))]
    a = csr_matrix((data, (ir, ic)), shape=(len(rows) + len(keys), n + m))
    upper = np.r_[np.ones(len(rows)), np.zeros(len(keys))]
    result = milp(
        np.r_[np.zeros(n), -np.ones(m)],
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(a, 0, upper),
        options={"mip_rel_gap": 0.0},
    )
    assert result.success and result.mip_gap == 0
    take = result.x[:n] > 0.5
    expected = keys[result.x[n + gi] > 0.5]
    assert np.array_equal(np.sort(frags[take]), expected)
    assert len(np.unique(left[take])) == take.sum()
    return take


def greedy_slot(left, frags, due, need):
    """Chronological C opportunities, earliest deadline first within a slot."""
    remaining = need.copy()
    take = np.zeros(len(left), bool)
    previous = -1
    for j in np.lexsort((frags, due, left)):
        event = left[j]
        if event == previous:
            continue
        target, part = divmod(int(frags[j]), 2)
        bit = 1 << part
        if remaining[target] & bit:
            remaining[target] ^= bit
            previous = event
            take[j] = True
    return take


def one_slot(left, frags, need):
    """Each C event supplies one missing fragment. Return an exact set of booked edges."""
    take = np.zeros(len(left), bool)
    bit = (1 << (frags & 1)).astype("u1")
    gids = frags // 2
    available = np.zeros(len(need), "u1")
    np.bitwise_or.at(available, gids, bit)
    pos = np.flatnonzero(((need[gids] & bit) != 0) & ((available[gids] & need[gids]) == need[gids]))
    if len(pos) == 0:
        return take
    events, ri = np.unique(left[pos], return_inverse=True)
    gaps, gi = np.unique(gids[pos], return_inverse=True)
    # Components touching any two-fragment load need a shared all-or-none constraint.
    split = need[gaps] == 3
    complex_edges = np.zeros(len(pos), bool)
    if split.any():
        p = len(events)
        n = p + len(gaps)
        a = csr_matrix((np.ones(len(ri), "i1"), (ri, p + gi)), shape=(n, n))
        _, components = connected_components(a, directed=False)
        complex_edges = np.isin(components[ri], components[p:][split])
        q = pos[complex_edges]
        take[q] = solve_splits(left[q], frags[q])
    # All other components reduce to a conventional event-to-load matching.
    q = pos[~complex_edges]
    if len(q):
        ei, ii = np.unique(left[q], return_inverse=True)
        ds, jj = np.unique(gids[q], return_inverse=True)
        a = csr_matrix((np.ones(len(q)), (ii, jj)), shape=(len(ei), len(ds)))
        matched = maximum_bipartite_matching(a, perm_type="column")
        selected = q[matched[ii] == jj]
        _, i = np.unique(left[selected], return_index=True)
        take[selected[i]] = True
        assert len(i) == np.count_nonzero(matched >= 0)
    assert len(np.unique(left[take])) == take.sum()
    return take


def root_info(w, loads, ordinals, cohorts):
    # These two static hypotheses come from the disassembly. No predictor
    # consults these addresses. Find the preceding producer in commit order.
    binary = w.split("_")[1]
    cases = {"bfs": ("BUStep", 0x4042B4, 0x4042BE), "cc": ("Afforest", 0x4047AC, 0x4047CB)}
    if binary not in cases:
        return []
    symbol, producer, target = cases[binary]
    children = np.flatnonzero(loads["pc"] == target)
    roots = np.flatnonzero(loads["pc"] == producer)
    prev = np.searchsorted(roots, children) - 1
    ok = prev >= 0
    parent = roots[prev[ok]]
    idx = children[ok]
    offset = loads["va"][idx].astype("i8") - loads["value"][parent].astype("i8")
    period = WINDOWS[w]["period"]
    lead = (
        loads["issue"][idx].astype("i8")
        - loads["issue"][parent].astype("i8")
        - loads["service"][parent].astype("i8")
    ) / period
    assert np.all(loads["bytes"][idx] == 4)
    assert np.all(loads["bytes"][parent] == 8)
    path = ROOT.parent / "external" / "gapbs" / binary
    sha = digest(path)
    out = []
    for label, mask in {"all": None, **cohorts}.items():
        if mask is None:
            picked = np.ones(len(children), bool)
        else:
            picked = np.isin(children, ordinals[mask])
        keep = picked[ok]
        issue = lead[keep]
        delta = offset[keep]

        def percentile(p, issue=issue):
            return float(np.percentile(issue, p)) if len(issue) else ""

        out.append(
            {
                "window": w,
                "symbol": symbol,
                "binary_sha256": sha,
                "producer": hex(producer),
                "consumer": hex(target),
                "cohort": label,
                "total": int(picked.sum()),
                "prior": int(keep.sum()),
                "exact": int((delta == 0).sum()),
                "plus4": int((delta == 4).sum()),
                "other": int(((delta != 0) & (delta != 4)).sum()),
                "before_issue": int((issue > 0).sum()),
                "lead_p10": percentile(10),
                "lead_p50": percentile(50),
                "lead_p90": percentile(90),
            }
        )
    return out


def run(w):
    r, e, g, a = labels(w)
    d = DATA / w
    meta = np.fromfile(d / "history_meta.bin", META)
    assert np.array_equal(meta["event"], r["event"])
    setup = json.loads((OUT / "predictor.json").read_text())
    vocab = setup["model"]["delta"]
    lines = np.fromfile(d / f"neural_{setup['seed']}.i8", "i1")
    assert len(lines) == len(r)
    loads = np.memmap(RAW / "m11" / w / "load.bin", mode="r", dtype=LOAD)
    ordinals = np.flatnonzero(loads["flags"] & 3)
    assert len(ordinals) == len(g)
    pc = loads["pc"][ordinals]
    timely = (e["flags"] & 1) != 0
    a = a[timely]
    e = e[timely]
    frag = e["id"]
    target = frag // 2
    assert np.all(pc[target] == meta["pc"][a])
    assert np.all(r["slot"][a] <= e["deadline"])
    assert len(np.unique(a.astype("i8") * 129 + e["delta"])) == len(a)
    need = g["need"] & ~g["observed"]

    def hit(mask):
        actual = g["observed"].copy()
        np.bitwise_or.at(actual, target[mask], 1 << (frag[mask] & 1))
        return actual == g["need"]

    pf = need == 0
    fixed = hit((e["flags"] & 4) != 0)
    neural = hit(e["delta"] == lines[a])
    result = {
        "pf": pf,
        "fixed": fixed,
        "neural": neural,
        "gained": neural & ~fixed,
        "lost": fixed & ~neural,
    }
    for size, keep in [
        (len(vocab), np.isin(e["delta"], vocab)),
        (len(DELTA), np.ones(len(a), bool)),
    ]:
        single = one_slot(a[keep], frag[keep], need)
        mask = np.zeros(len(a), bool)
        selected = np.flatnonzero(keep)
        greedy = greedy_slot(a[keep], frag[keep], e["deadline"][keep], need)
        result["greedy" + str(size)] = hit(selected[greedy])
        mask[selected[single]] = True
        result["one" + str(size)] = hit(mask)
        result["union" + str(size)] = hit(keep)
        assert result["greedy" + str(size)].sum() <= result["one" + str(size)].sum()
        assert np.all(~result["one" + str(size)] | result["union" + str(size)])
    with (OUT / "windows.csv").open() as f:
        (ref,) = [
            s
            for s in csv.DictReader(f)
            if s["window"] == w
            and s["name"] == "neural"
            and s["mode"] == "parallel"
            and int(s["seed"]) == setup["seed"]
            and s["service"] == "-1"
        ]
    for k in ["pf", "fixed", "gained", "lost"]:
        assert int(ref[k]) == result[k].sum()
    assert int(ref["hit"]) == neural.sum()
    keys, index = np.unique(pc, return_inverse=True)
    counts = {k: np.bincount(index[mask], minlength=len(keys)) for k, mask in result.items()}
    rows = []
    for j, k in enumerate(keys):
        group = {key: int(value[j]) for key, value in counts.items()}
        rows.append(
            dict(
                window=w,
                program=w.split("_")[1],
                pc=hex(int(k)),
                gaps=int((index == j).sum()),
                **group,
                net=group["gained"] - group["lost"],
                greedy8_net=group["greedy8"] - group["fixed"],
                greedy128_net=group["greedy128"] - group["fixed"],
                one8_net=group["one8"] - group["fixed"],
                one128_net=group["one128"] - group["fixed"],
            )
        )
    roots = root_info(
        w,
        loads,
        ordinals,
        {
            "gaps": np.ones(len(g), "?"),
            "neural_gained": result["gained"],
            "one128_added": result["one128"] & ~pf,
        },
    )
    print(
        w,
        sum(q["net"] for q in rows),
        sum(q["one8_net"] for q in rows),
        sum(q["one128_net"] for q in rows),
        flush=True,
    )
    return rows, roots


def write(name, rows):
    with (REPORT / name).open("w") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    REPORT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(p.parse_args().jobs) as pool:
        outputs = list(pool.map(run, LATER))
    rows = [r for pc, roots in outputs for r in pc]
    write("oracle_windows.csv", rows)
    write("oracle_pointers.csv", [r for pc, roots in outputs for r in roots])
    grouped = {}
    for r in rows:
        key = r["program"], r["pc"]
        dst = grouped.setdefault(key, {"program": r["program"], "pc": r["pc"]})
        for k, v in r.items():
            if k not in ("program", "window", "pc"):
                dst[k] = dst.get(k, 0) + v
    ordered = sorted(grouped.values(), key=lambda r: -r["net"])
    write("oracle_pc.csv", ordered)
    print({k: sum(r[k] for r in rows) for k in ordered[0] if k not in ("program", "pc")})


if __name__ == "__main__":
    main()
