"""Reconcile integer plans with actual execution and compare at fixed work."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import means, number
from dual_data import EARLY, LATER, OUT, SEEDS
from dual_fit import cost
from dual_trials import variants
from group_audit import verify
from group_results import compare, totals
from group_trials import OUT as GROUPS
from group_trials import read, write
from list_results import exact
from route_coverage import breakdown

DUAL = (
    "queries",
    "pair",
    "single",
    "disagree",
    "distance",
    "reused",
    "pending",
    "busy",
    "macs",
    "delay",
    "split",
    "second",
)


def audit(row):
    def value(k):
        return int(row.get("learned_dual_" + k) or 0)

    rule = {**variants("early"), **variants("later")}[row["arm"]]
    assert value("queries") == sum(
        value(k) for k in ("pair", "single", "reused", "pending", "busy")
    )
    assert value("pair") >= value("disagree")
    assert value("second") <= value("split") <= value("queries")
    if not rule.get("split"):
        assert value("split") == 0
    if "decoder" in rule:
        r = rule["decoder"]
        assert not r["pairs_only"] or not value("single")
        assert value("macs") == sum(
            cost(r["heads"], r["width"], i)["macs"] * value(k)
            for i, k in enumerate(("single", "pair"), 1)
        )
    else:
        assert not value("queries")
    if row["arm"] == "rules":
        assert int(row.get("learned_null") or 0) == 0
        assert int(row.get("learned_linked_scored") or 0) == int(row.get("learned_pass_b") or 0)
        assert int(row.get("learned_local_queries") or 0) == sum(
            int(row.get("learned_" + k) or 0) for k in ("pass_a", "local_gate_busy")
        )
    stamp = verify(row)
    n = int(row["load_commits"])
    w = row["window"]
    ids = np.fromfile(DATA / (w + ".u8"), "u1")
    assert len(ids) == n
    y = live(row, source(w, n))
    measure = breakdown(ids & 3, y, (ids & 32) != 0)
    print("checked", w, row["seed"], row["arm"], flush=True)
    return stamp, measure


def summary(stage, index):
    if stage != "later":
        return
    base = exact(read(GROUPS / "head.csv"))
    base.update(exact(read(GROUPS / "isolated.csv")))
    base.update(exact(read(GROUPS / "gates.csv")))
    for key, stamp in exact(read(GROUPS / "head_audit.csv")).items():
        base[key].update(stamp)
    paired = []
    for arm in variants(stage):
        if arm == "control":
            for w in LATER:
                x = index[arm, str(SEEDS[0]), w]
                y = base["fixed", str(SEEDS[0]), w]
                for k in (
                    "online_ticks",
                    "dram_bytes",
                    "rob_pending",
                    "rob_zero",
                    "load_wait_ticks",
                    "rob_sha256",
                    "demand_sha256",
                    "fills_sha256",
                    "outcome_sha256",
                ):
                    assert x[k] == y[k], (w, k)
            continue
        for seed in map(str, SEEDS):
            for scope in ("all", *LATER, "no_pr", "no_bc", "no_bfs_cc"):
                subset = [
                    w
                    for w in LATER
                    if scope in ("all", w)
                    or (scope.startswith("no_") and w.split("_")[1] not in scope.split("_")[1:])
                ]
                runs = [index[arm, seed, w] for w in subset]
                r = dict(arm=arm, seed=seed, scope=scope, **totals(runs))
                for prefix in (
                    "fast",
                    "conventional",
                    "fixed",
                    "b_only",
                    "open_root",
                    "open",
                    "shared",
                    "constant",
                    "two",
                    "charged",
                    "short",
                    "uniform",
                    "rules",
                ):
                    ref = [
                        (
                            index
                            if prefix
                            in ("shared", "constant", "two", "charged", "uniform", "short", "rules")
                            else base
                        )[prefix, "0" if prefix in ("fast", "conventional") else seed, w]
                        for w in subset
                    ]
                    change = compare(runs, ref)
                    r.update({k + "_vs_" + prefix: v for k, v in change.items()})
                r["worst_vs_conventional"] = min(
                    100
                    * (
                        float(row["ipc"]) / float(base["conventional", "0", row["window"]]["ipc"])
                        - 1
                    )
                    for row in runs
                )
                for k in (
                    "timely",
                    "original_misses",
                    "gained",
                    "lost",
                    "net",
                    "gained_from_residual",
                    "reference_residual",
                    "late",
                    "miss",
                ):
                    r[k] = sum(number(x, k) for x in runs)
                r["coverage"] = 100 * r["timely"] / r["original_misses"]
                r["gap_recovery"] = 100 * r["gained_from_residual"] / r["reference_residual"]
                for k in DUAL:
                    r["dual_" + k] = sum(number(x, "learned_dual_" + k) for x in runs)
                r["dual_mean_lead"] = (
                    r["dual_distance"] / r["dual_queries"] if r["dual_queries"] else ""
                )
                r["dual_fresh_delay"] = (
                    r["dual_delay"] / (r["dual_single"] + r["dual_pair"])
                    if r["dual_single"] + r["dual_pair"]
                    else ""
                )
                for k in (
                    "l2_mshr_blocked_cycles_per_ki",
                    "controller_avg_read_queue",
                    "l2_demand_misses_per_ki",
                ):
                    assert all(k in x for x in runs)
                    r[k] = sum(number(x, k) for x in runs) / len(runs)
                paired.append(r)
    write(OUT / "results_by_seed.csv", paired)
    write(OUT / "results.csv", list(means(paired, ["arm", "scope"], list(paired[0])[3:])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["early", "probe", "later"])
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--summary-only", action="store_true")
    opt = cli.parse_args()
    stage = opt.stage
    data = read(OUT / (stage + ".csv"))
    assert set(exact(data)) == {
        (a, str(s), w)
        for a in variants(stage)
        for w in (EARLY if stage != "later" else LATER)
        for s in (SEEDS[:1] if stage != "later" or a == "control" else SEEDS)
    }
    path = OUT / (stage + "_audit.csv")
    if not opt.summary_only:
        with ProcessPoolExecutor(opt.jobs) as pool:
            results = list(pool.map(audit, data))
        checked = [dict(**stamp, **t) for stamp, t in results]
        assert len({r["manifest"] for r in checked}) == len(data)
        assert len({r["executable"] for r in checked}) == 1
        write(path, checked)
    stamps = exact(read(path))
    index = exact(data)
    for k, r in index.items():
        assert r["run"].endswith(stamps[k]["manifest"][:16])
        r.update(stamps[k])
    summary(stage, index)


if __name__ == "__main__":
    main()
