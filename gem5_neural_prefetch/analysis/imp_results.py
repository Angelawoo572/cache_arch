"""Compare complete runs of Fast, Fast + IMP, Fast + B and Fast + A + B.

Use the same NoPF miss cohort and Fast execution as the transfer experiments.
Calculate direct gains and losses by retired ordinal, PC and virtual address.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import geometric_mean, mean, stdev

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import group, number
from group_audit import verify
from group_trials import SEEDS, read, write
from imp_trials import DEFAULT, OUT, finalists
from list_results import exact
from np_streams import Capture
from route_audit import digest
from route_coverage import breakdown
from transfer_inputs import ROOT, length
from transfer_links import load
from transfer_results import collection, data, observation
from transfer_trials import FULL, GRAPH, TARGETS

NEURAL = ("b_only", FULL)
WINDOWS = (*GRAPH, *TARGETS)


def reference(w, fast):
    """Use the previously audited miss mask and recheck the actual Fast outcomes."""
    if w in GRAPH:
        ref = source(w, int(fast["load_commits"]))
        original = (ref[:, 9] & 32) != 0
        recorded = np.fromfile(DATA / (w + ".u8"), "u1")
        y = live(fast, ref)
        assert np.array_equal(y, recorded & 3)
        assert np.array_equal(original, (recorded & 32) != 0)
    else:
        t = load(w)
        cap = Capture(ROOT / "raw/runs" / (w + "__nopf") / "capture")
        ref = np.column_stack(
            (t.pc.view("u8"), t.va.view("u8"), cap.stream("load_time").read()[:, 1])
        )
        original = t.miss
        assert digest(original) == fast["original_sha256"]
        y = live(fast, ref)
        assert digest(y) == fast["outcome_sha256"]
    assert int(original.sum()) == int(fast["original_misses"])
    return ref, original, y


def check_imp(row):
    """Count attempts separately from successful admissions and issued packets."""
    distance = int(row["arm"].removeprefix("imp"))
    assert int(row["imp_distance"]) == distance
    assert int(row["learned_loads"]) == int(row["load_commits"])
    assert int(row["imp_offers"]) <= int(row["imp_reads"])
    for field in ("admitted", "two_way", "two_level"):
        assert int(row["imp_" + field]) <= int(row["imp_offers"])
    assert int(row["imp_second_level_sent"]) <= int(row["learned_children_sent"])
    assert int(row["issued_btu_l3"]) == 0 and int(row["issued_btu_l2"]) == int(
        row["issued_btu"]
    )


def check_descriptor(row):
    manifest = json.loads((ROOT / row["run"] / "complete.json").read_text())
    args = manifest["args"]
    path = Path(args[args.index("--neural-config") + 1])
    assert str(path) in manifest["sha256"]
    descriptor = ["imp1", row["arm"].removeprefix("imp")]
    if int(row["imp_update_capacity"]) != 8:
        descriptor.append(row["imp_update_capacity"])
    assert path.read_text().split() == descriptor
    assert args[args.index("--arm") + 1] == row["mode"]
    return manifest["sha256"][str(path)]


def compare(original, fast, imp, other):
    """Only an ordinal join can reveal timely swaps when the net change is zero."""
    match = breakdown(imp, other, original)
    assert match["timely"] - match["reference_timely"] == match["net"]
    # Of the gains and losses, isolate the subset Fast also failed to serve on time.
    unserved = original & (fast != 0)
    return {
        "gained": match["gained"],
        "lost": match["lost"],
        "net": match["net"],
        "only_test": int(np.count_nonzero(unserved & (imp != 0) & (other == 0))),
        "only_imp": int(np.count_nonzero(unserved & (imp == 0) & (other != 0))),
    }


def change(value, base):
    return 100 * (float(value) / float(base) - 1) if float(base) else ""


def check_window(task):
    w, fast, baselines, learned = task
    ref, original, f = reference(w, fast)
    stamps, fits = [], []
    outcomes = {}
    for arm, row in baselines.items():
        check_imp(row)
        stamp = verify(row, reproduce=False, reference=ref, bounds=length(w))
        y = live(row, ref)
        assert digest(y) == stamp["outcome_sha256"]
        outcomes[arm] = y
        stamp.update(
            **breakdown(f, y, original),
            descriptor_sha256=check_descriptor(row),
            original_sha256=digest(original),
            no_prefetch_ipc=fast["no_prefetch_ipc"],
        )
        stamps.append(stamp)
        row.update(stamp)

    for row in [fast, *baselines.values(), *learned]:
        arm = row["arm"]
        for field in ("window", "mode", "warmup", "roi_insts", "load_commits", "period"):
            assert row[field] == fast[field], (arm, w, field)
        if arm in NEURAL:
            y = live(row, ref)
            assert digest(y) == row["outcome_sha256"]
        else:
            y = f if arm == "fast" else outcomes[arm]
        # Check that the archived gain/loss counts use the same miss population.
        match = breakdown(f, y, original)
        for field in ("timely", "gained", "lost", "net", "original_misses"):
            assert int(row[field]) == match[field], (arm, w, field)
        score = observation(row, fast)
        score["mean_output_queue"] = number(row, "btu_q_sum") / int(row["pressure_samples"])
        score["xlat_faults"] = number(row, "xlat_faults")
        for a, imp in baselines.items():
            score["vs_" + a] = change(row["ipc"], imp["ipc"])
            score["dram_" + a] = change(row["dram_bytes_per_ki"], imp["dram_bytes_per_ki"])
            score["cycles_vs_" + a] = float(row["cycles"]) - float(imp["cycles"])
            score["pending_vs_" + a] = int(row["rob_pending"]) - int(imp["rob_pending"])
            diff = compare(original, f, outcomes[a], y)
            score.update({k + "_vs_" + a: v for k, v in diff.items()})
        fits.append(dict(suite=collection(w), window=w, arm=arm, seed=row["seed"], **score))
    print(w, len(stamps), "IMP runs checked,", len(fits), "paired records", flush=True)
    return stamps, fits


def geomean_change(values):
    if -100 in values:
        return -100.0
    return 100 * (geometric_mean(1 + v / 100 for v in values) - 1)


def aggregate(rows, baselines):
    """Aggregate windows within a fit before taking means over training fits."""

    def total(k):
        return sum(r[k] for r in rows)

    result = {"windows": len(rows)}
    for metric in (
        "vs_fast",
        "vs_nopf",
        "dram_fast",
        *("vs_" + a for a in baselines),
        *("dram_" + a for a in baselines),
    ):
        vals = [r[metric] for r in rows]
        result[metric] = geomean_change(vals) if "" not in vals else ""
    for k in (
        "cycles",
        "issued",
        "supplemental",
        "useful",
        "late_issues",
        "original_misses",
        "timely",
        "gained",
        "lost",
        "net",
        "rob_pending",
        "issue_full",
        "xlat_hits",
        "xlat_misses",
        "xlat_rejected",
        "xlat_faults",
    ):
        result[k] = total(k)
    for k in (
        "l2_mshr_blocked_cycles_per_ki",
        "l3_mshr_blocked_cycles_per_ki",
        "controller_avg_read_queue",
        "mean_output_queue",
    ):
        result[k] = mean(r[k] for r in rows)
    for name, n, d in (
        ("accuracy", total("useful"), total("issued")),
        ("timeliness", total("useful"), total("useful") + total("late_issues")),
        ("coverage", total("timely"), total("original_misses")),
    ):
        result[name] = 100 * n / d if d else ""
    for a in baselines:
        for k in ("cycles", "pending", "gained", "lost", "net", "only_imp", "only_test"):
            item = k + "_vs_" + a
            result[item] = total(item)
        result["wins_vs_" + a] = sum(r["vs_" + a] > 0 for r in rows)
        result["ties_vs_" + a] = sum(r["vs_" + a] == 0 for r in rows)
    return result


def average(rows, columns):
    for key, trials in group(rows, *columns).items():
        rollup = dict(zip(columns, key, strict=True), runs=len(trials))
        seeds = {r["seed"] for r in trials}
        expected = set(map(str, SEEDS)) if rollup["arm"] in NEURAL else {"0"}
        assert seeds == expected and len(seeds) == len(trials)
        for field in trials[0]:
            if field in columns or field == "seed":
                continue
            values = [r[field] for r in trials]
            rollup[field] = mean(values) if "" not in values else ""
            rollup[field + "_sd"] = (
                stdev(values) if "" not in values and len(values) > 1 else ""
            )
        yield rollup


def summarize(fits, baselines, prefix):
    exact(fits)
    suites = []
    for (arm, seed), batch in group(fits, "arm", "seed").items():
        assert {r["window"] for r in batch} == set(WINDOWS)
        for name, ws in (("graph", GRAPH), ("non_graph", TARGETS), ("all", WINDOWS)):
            subset = [r for r in batch if r["window"] in ws]
            suites.append(dict(suite=name, arm=arm, seed=seed, **aggregate(subset, baselines)))
    write(OUT / (prefix + "windows_by_seed.csv"), fits)
    write(OUT / (prefix + "windows.csv"), list(average(fits, ("suite", "window", "arm"))))
    write(OUT / (prefix + "suites_by_seed.csv"), suites)
    write(OUT / (prefix + "suites.csv"), list(average(suites, ("suite", "arm"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--wide", action="store_true", help="Score the deeper training queue")
    opts = parser.parse_args()
    arms = (DEFAULT,) if opts.wide else finalists()
    prefix = "wide_" if opts.wide else ""
    trials = exact(read(OUT / ("buffer_runs.csv" if opts.wide else "runs.csv")))
    assert all((int(r["imp_update_capacity"]) > 8) == opts.wide for r in trials.values())
    assert set(trials) == {(a, "0", w) for a in arms for w in WINDOWS}
    db = data()
    tasks = [
        (
            w,
            db["fast", "0", w],
            {a: trials[a, "0", w] for a in arms},
            [db[a, str(s), w] for a in NEURAL for s in SEEDS],
        )
        for w in WINDOWS
    ]
    stamps, fits = [], []
    with ProcessPoolExecutor(opts.jobs) as pool:
        for checked, batch in pool.map(check_window, tasks):
            stamps.extend(checked)
            fits.extend(batch)
    assert len({s["manifest"] for s in stamps}) == len(stamps)
    assert len({s["executable"] for s in stamps}) == 1
    write(OUT / (prefix + "runs_audit.csv"), stamps)
    summarize(fits, arms, prefix)


if __name__ == "__main__":
    main()
