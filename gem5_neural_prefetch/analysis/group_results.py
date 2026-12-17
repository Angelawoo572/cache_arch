"""Pair frozen interventions on the same instructions and initial checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import change, group, means, number
from group_profile import GROUPS, NAMES
from group_trials import OUT, PHASES, REFERENCE, SEEDS, read, windows, write
from list_results import exact
from route_results import quality

CONTROL = ("fast", "conventional", "fixed")
# Positive changes always mean the named arm is faster than its comparator.
COMPARE = [
    ("fixed", a)
    for a in (
        "spatial",
        "linked",
        "b_only",
        "attention1",
        "attention2",
        "open",
        "open_local",
        "open_root",
        "counts",
        "geometric",
        "rank_swap",
        "adaptive",
    )
]
COMPARE.extend(
    [
        ("rank_swap", "geometric"),
        ("linked", "fast"),
        ("b_only", "fast"),
        ("linked", "b_only"),
        ("spatial", "fast"),
        ("attention1", "b_only"),
        ("attention2", "b_only"),
    ]
)
COUNT = (
    "cycles",
    "issued_btu",
    "used_btu",
    "late_btu",
    "filled_btu",
    "issue_full",
    "jobs_full",
    "xlat_hits",
    "xlat_misses",
    "xlat_rejected",
    "rob_zero",
    "rob_preissue",
    "rob_pending",
    "rob_returned",
    "rob_nonload",
    "load_commits",
)
LEARNED = (
    "local_sent",
    "children_sent",
    "roots_sent",
    "multi_key",
    "rank_changed",
    "attention_jobs",
    "null",
    "chosen",
    "macs",
    "a_only",
    "b_only",
    "both",
    "neither",
    "mac_drops",
    "decision_drops",
    "indicator_drops",
    "a_evaluated",
    "return_plans",
)


def index(phases):
    rows = []
    for p in phases:
        batch = read(OUT / (p + ".csv"))
        assert exact(batch).keys() == exact(read(OUT / (p + "_audit.csv"))).keys()
        rows.extend(batch)
    return exact(rows)


def totals(rows):
    def total(k):
        return sum(number(r, k) for r in rows)

    out = {k: total(k) for k in COUNT}
    out.update({k: total("learned_" + k) for k in LEARNED})
    out.update(quality(*[out[k] for k in ("issued_btu", "used_btu", "late_btu")]))
    out["mac_load"] = out["macs"] / out["load_commits"]
    out["head"] = out["rob_pending"] + out["rob_returned"] + out["rob_preissue"]
    out["all_accuracy"] = (
        100
        * sum(total("used_" + k) for k in ("stride", "spp", "btu"))
        / sum(total("issued_" + k) for k in ("stride", "spp", "btu"))
    )
    return out


def compare(rows, ref):
    assert all(
        r["window"] == p["window"]
        and r["load_commits"] == p["load_commits"]
        and r["period"] == p["period"]
        for r, p in zip(rows, ref, strict=True)
    )
    diffs = [float(r["cycles"]) - float(p["cycles"]) for r, p in zip(rows, ref, strict=True)]
    return {
        "ipc": change(rows, ref, "ipc"),
        "dram": change(rows, ref, "dram_bytes_per_ki"),
        "wins": sum(d < 0 for d in diffs),
        "ties": diffs.count(0),
        "cycles": sum(diffs),
        "pending": sum(
            int(r["rob_pending"]) - int(p["rob_pending"]) for r, p in zip(rows, ref, strict=True)
        ),
    }


def contrast(index, phases):
    data = []
    arms = [a for p in phases for a in PHASES[p]]
    ws = windows()
    for w in ["all", *ws, "no_pr", "no_bc", "no_bfs_cc"]:
        subset = [
            u
            for u in ws
            if u == w
            or w == "all"
            or (w.startswith("no_") and u.split("_")[1] not in w.split("_")[1:])
        ]
        for s in SEEDS:
            paired = {
                a: [index[a, "0" if a in REFERENCE else str(s), u] for u in subset] for a in arms
            }
            for a in arms:
                if a in REFERENCE and s != SEEDS[0]:
                    continue
                r = dict(arm=a, scope=w, seed=0 if a in REFERENCE else s, **totals(paired[a]))
                for b in CONTROL:
                    if a in REFERENCE and b not in REFERENCE:
                        continue
                    r.update({k + "_vs_" + b: v for k, v in compare(paired[a], paired[b]).items()})
                data.append(r)
    fields = list(dict.fromkeys(k for r in data for k in list(r)[3:]))
    summary = list(means(data, ["arm", "scope"], fields))
    for r in summary:
        for k in ("fast", "conventional", "fixed"):
            if "wins_vs_" + k in r:
                r["win_pairs_vs_" + k] = round(r["wins_vs_" + k] * r["seeds"])
    write(OUT / "controls_seeds.csv", data)
    write(OUT / "controls.csv", summary)
    comparisons = []
    for a, b in COMPARE:
        if a not in paired or b not in paired:
            continue
        for s in SEEDS:
            for w in ["all", *ws]:

                def cases(arm):
                    return [
                        index[arm, "0" if arm in REFERENCE else str(s), u]
                        for u in ws
                        if u == w or w == "all"
                    ]

                x, y = cases(a), cases(b)
                row = dict(arm=a, base=b, scope=w, seed=s, **compare(x, y))
                first, second = totals(x), totals(y)
                for k in (
                    "macs",
                    "head",
                    "issued_btu",
                    "local_sent",
                    "roots_sent",
                    "children_sent",
                ):
                    row["delta_" + k] = first[k] - second[k]
                comparisons.append(row)
    write(OUT / "effects_by_seed.csv", comparisons)
    write(
        OUT / "effects.csv",
        list(means(comparisons, ["arm", "base", "scope"], list(comparisons[0])[4:])),
    )


def intersections(idx, w):
    raw = np.fromfile(DATA / (w + ".u8"), "u1")
    ref = source(w, len(raw))
    part = np.fromfile(GROUPS / (w + ".u8"), "u1")
    fast = live(idx["fast", "0", w], ref)
    gap = ((raw & 32) != 0) & np.isin(fast, [1, 2])
    assert np.array_equal(fast, raw & 3)
    rows = []
    for s in SEEDS:
        # Conditional on an original Fast gap, two enabling experiments
        # define a disjoint crossing. A third, intact run validates the union.
        states = []
        for arm in ("spatial", "linked", "fixed"):
            r = idx[arm, str(s), w]
            states.append(live(r, ref)[gap] == 0)
        code = states[0].astype("u1") + states[1] * 2 + states[2] * 4
        cells = np.bincount((8 * part[gap] + code).astype("i8"), minlength=8 * len(NAMES)).reshape(
            -1, 8
        )
        # Repeat against a full removal of A as a check on compute contention.
        b = live(idx["b_only", str(s), w], ref)[gap]
        states.append(b == 0)
        residual = np.isin(b, [1, 2])
        extras = {
            "off_timely": states[3],
            "off_residual": residual,
            "residual_rescued": residual & states[2],
            "off_gained": ~states[3] & states[2],
            "off_lost": states[3] & ~states[2],
            "off_shared": states[3] & states[0],
            "off_spatial_only": ~states[3] & states[0],
            "off_b_only": states[3] & ~states[0],
            "off_neither": ~states[3] & ~states[0],
        }
        sums = {
            k: np.bincount(part[gap], weights=x, minlength=len(NAMES)) for k, x in extras.items()
        }
        assert cells.sum() == int(gap.sum())
        for name, c in zip((*NAMES, "all"), [*cells, cells.sum(axis=0)], strict=True):
            n, a, b, both, new, ka, kb, kboth = map(int, c)
            rows.append(
                {
                    "scope": w,
                    "seed": s,
                    "group": name,
                    "gaps": int(c.sum()),
                    "neither": n + new,
                    "a_only": a + ka,
                    "b_only": b + kb,
                    "shared": both + kboth,
                    "combined": new + ka + kb + kboth,
                    "combined_only": new,
                    "retained_a": ka,
                    "retained_b": kb,
                    "retained_shared": kboth,
                    "union_lost": a + b + both,
                    "vs_b": new + ka - b - both,
                    "vs_a": new + kb - a - both,
                    **{
                        k: int(x.sum() if name == "all" else x[NAMES.index(name)])
                        for k, x in sums.items()
                    },
                }
            )
    print("Crossed paths", w, flush=True)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--through", choices=("isolated", "gates", "selectors"), default="selectors")
    cli.add_argument("--skip-crossing", action="store_true")
    args = cli.parse_args()
    phases = list(PHASES)[1 : list(PHASES).index(args.through) + 1]
    data = index(phases)
    contrast(data, phases)
    if args.skip_crossing:
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(partial(intersections, data), windows()) for r in part]
    fields = list(rows[0])[3:]
    for (s, name), items in group(rows, "seed", "group").items():
        assert len(items) == len(windows())
        rows.append(
            dict(scope="all", seed=s, group=name, **{k: sum(r[k] for r in items) for k in fields})
        )
    write(OUT / "crossing_by_seed.csv", rows)
    write(OUT / "crossing.csv", list(means(rows, ["scope", "group"], fields)))


if __name__ == "__main__":
    main()
