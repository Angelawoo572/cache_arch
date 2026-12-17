"""Verify whole-window executions and compare fixed paths with intact schedules."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import geometric_mean, mean, stdev

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import number
from group_audit import verify
from group_trials import OUT as GROUPS
from group_trials import SEEDS, read
from list_results import exact
from np_streams import Capture
from online_runs import digest, write
from route_audit import digest as data_hash
from route_coverage import breakdown
from transfer_inputs import ADDED, OUT, ROOT, length
from transfer_links import load
from transfer_trials import DETERMINISTIC, GRAPH, MODELS, TARGETS, keys

PATHS = {"fast": "Fast", "a_only": "A", "b_only": "B", "root_broad": "A+B"}


def collection(w):
    if w in GRAPH:
        return "graph"
    if w.split("__")[0] in ADDED:
        return "numerical"
    return "validation"


def check_window(batch):
    w = batch[0]["window"]
    assert all(r["window"] == w for r in batch)
    warmup, measure = length(w)
    if w in GRAPH:
        ref = source(w, int(batch[0]["load_commits"]))
        archive = np.fromfile(DATA / (w + ".u8"), "u1")
        original = (archive & 32) != 0
        fast = archive & 3
        nopf_ipc = ""
    else:
        t = load(w)
        cap = Capture(ROOT / "raw/runs" / (w + "__nopf") / "capture")
        ref = np.column_stack(
            (t.pc.view("u8"), t.va.view("u8"), cap.stream("load_time").read()[:, 1])
        )
        original = t.miss
        nopf_ipc = measure * t.period / (cap.counts["finish_tick"] - cap.counts["enable_tick"])
        del t
        (base,) = [r for r in batch if r["arm"] == "fast"]
        fast = live(base, ref)
    assert len(fast) == len(ref) == len(original)
    frozen = {(r["arm"], int(r["seed"])): r["sha256"] for r in read(OUT / "descriptors.csv")}
    checks = []
    for r in batch:
        a = r["arm"]
        stamp = verify(r, reproduce=False, reference=ref, bounds=(warmup, measure))
        if a == "a_only":
            assert not any(
                number(r, "learned_" + k)
                for k in ("roots_sent", "children_sent", "mac_b", "linked_scored", "evaluated")
            )
        row = live(r, ref)
        match = breakdown(fast, row, original)
        assert match["timely"] - match["reference_timely"] == match["net"]
        stamp.update(**match, no_prefetch_ipc=nopf_ipc, original_sha256=data_hash(original))
        if a not in DETERMINISTIC:
            j = json.loads((ROOT / r["run"] / "complete.json").read_text())
            i = j["args"].index("--neural-config") + 1
            stamp["model_sha256"] = digest(Path(j["args"][i]))
            assert stamp["model_sha256"] == frozen[a, int(r["seed"])]
        checks.append(stamp)
    print(w, len(batch), "verified", int(original.sum()), "original misses", flush=True)
    return checks


def audit(pilot, jobs):
    name = "pilot" if pilot else "runs"
    data = read(OUT / (name + ".csv"))
    actual = exact(data)
    expected = [
        (a, str(s), w)
        for w, a, s in keys()
        if not pilot or (w == "micro_stride__o0" and s in (0, SEEDS[0]))
    ]
    assert len(actual) == len(expected) and set(actual) == set(expected)
    batches = [[r for r in data if r["window"] == w] for w in sorted({r["window"] for r in data})]
    with ProcessPoolExecutor(jobs) as pool:
        stamps = [q for rows in pool.map(check_window, batches) for q in rows]
    assert len({r["manifest"] for r in stamps}) == len(data)
    write(OUT / (name + "_audit.csv"), stamps)


def data():
    fresh = exact(read(OUT / "runs.csv"))
    checked = exact(read(OUT / "runs_audit.csv"))
    assert set(fresh) == set(checked)
    for k, r in fresh.items():
        assert Path(r["run"]).name == checked[k]["manifest"][:16]
        r.update(checked[k])
    for stage, keep in (("head", DETERMINISTIC),):
        audit = exact(read(GROUPS / (stage + "_audit.csv")))
        counts = {}
        for r in read(GROUPS / (stage + "_groups_by_seed.csv")):
            k = (r["arm"], r["seed"], r["window"])
            q = counts.setdefault(k, {})
            for field in ("original", "timely", "gained", "lost", "rescued", "gap"):
                q[field] = q.get(field, 0) + int(r[field])
        for k, r in exact(read(GROUPS / (stage + ".csv"))).items():
            if r["arm"] not in keep:
                continue
            assert Path(r["run"]).name == audit[k]["manifest"][:16]
            v = counts[k]
            r.update(
                original_misses=v["original"],
                timely=v["timely"],
                gained=v["gained"],
                lost=v["lost"],
                net=v["gained"] - v["lost"],
                reference_residual=v["gap"],
                gained_from_residual=v["rescued"],
            )
            assert k not in fresh
            fresh[k] = r
    archive = OUT.parent / "dual"
    audit = exact(read(archive / "later_audit.csv"))
    for k, r in exact(read(archive / "later.csv")).items():
        if r["arm"] != "root_broad":
            continue
        assert k not in fresh and Path(r["run"]).name == audit[k]["manifest"][:16]
        r.update(audit[k])
        fresh[k] = r
    # Graph NoPF was already measured for every conventional budget. Use the
    # same fixed-instruction comparison as the archived baseline report.
    no_pf = {}
    for r in read(ROOT / "measurement/traversal/results/windows.csv"):
        w = r["workload"] + "__o" + r["offset"]
        if w in GRAPH and r["arm"] == "nopf":
            ref = (int(r["instructions"]), int(r["loads"]), float(r["ipc"]))
            previous = no_pf.setdefault(w, ref)
            assert previous == ref
    assert set(no_pf) == set(GRAPH)
    for (_, _, w), r in fresh.items():
        if w in GRAPH:
            insts, loads, ipc = no_pf[w]
            assert (int(r["roi_insts"]), int(r["load_commits"])) == (insts, loads)
            r["no_prefetch_ipc"] = ipc
    return fresh


def observation(r, fast, d32):
    def n(k):
        return number(r, k)

    def pc(u, v):
        return 100 * u / v if v else ""

    def delta(k, ref):
        v = number(ref, k)
        return 100 * (n(k) / v - 1) if v else ""

    def total(k):
        return sum(n(k + "_" + b) for b in ("stride", "spp", "btu"))

    useful, issued, late = map(total, ("used", "issued", "late"))
    assert n("original_misses") == number(fast, "original_misses")
    assert n("timely") - number(fast, "timely") == n("net")
    out = {
        "ipc": n("ipc"),
        "cycles": n("cycles"),
        "vs_fast": delta("ipc", fast),
        "vs_d32": delta("ipc", d32),
        "dram_fast": delta("dram_bytes_per_ki", fast),
        "dram_d32": delta("dram_bytes_per_ki", d32),
        "no_prefetch_ipc": n("no_prefetch_ipc"),
        "vs_nopf": 100 * (n("ipc") / n("no_prefetch_ipc") - 1),
        "issued": issued,
        "useful": useful,
        "late_issues": late,
        "supplemental": n("issued_btu"),
        "per_ki": 1000 * n("issued_btu") / n("roi_insts"),
        "accuracy": pc(useful, issued),
        "timeliness": pc(useful, useful + late),
        "supplemental_accuracy": pc(n("used_btu"), n("issued_btu")),
        "supplemental_timeliness": pc(n("used_btu"), n("used_btu") + n("late_btu")),
        "coverage": pc(n("timely"), n("original_misses")),
        "recovery": pc(n("gained_from_residual"), n("reference_residual")),
        "pending_change": n("rob_pending") - number(fast, "rob_pending"),
        "macs_per_load": n("learned_macs") / n("load_commits"),
        "local_admit": pc(n("learned_pass_a"), n("learned_local_scored")),
        "root_admit": pc(n("learned_pass_b"), n("learned_linked_scored")),
    }
    for key in (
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
        "l2_mshr_blocked_cycles_per_ki",
        "l3_mshr_blocked_cycles_per_ki",
        "controller_avg_read_queue",
        "dram_bytes_per_ki",
        "load_commits",
    ):
        out[key] = n(key)
    for key in (
        "local_sent",
        "roots_sent",
        "children_sent",
        "local_scored",
        "linked_scored",
        "pass_a",
        "pass_b",
        "both",
        "edges",
        "list_plans",
        "mac_drops",
        "mac_indicator",
        "mac_a",
        "mac_b",
        "mac_wait",
    ):
        out[key] = n("learned_" + key)
    return out


def window_results(db):
    result, fits = [], []
    for w in (*GRAPH, *TARGETS):
        fast, d32 = (db[k, "0", w] for k in ("fast", "conventional"))
        for a in (*DETERMINISTIC, *MODELS):
            batch = [db[a, str(s), w] for s in ((0,) if a in DETERMINISTIC else SEEDS)]
            info = {"suite": collection(w), "window": w, "arm": a}
            raw = [observation(r, fast, d32) for r in batch]
            fits.extend(
                dict(**info, seed=r["seed"], **stats) for r, stats in zip(batch, raw, strict=True)
            )
            row = dict(**info, runs=len(raw))
            for field in raw[0]:
                values = [float(r[field]) for r in raw if r[field] != ""]
                row[field] = mean(values) if len(values) == len(raw) else ""
                row[field + "_sd"] = stdev(values) if len(values) == len(raw) > 1 else ""
            result.append(row)
    write(OUT / "windows_by_seed.csv", fits)
    write(OUT / "windows.csv", result)


def route(db, w, seed):
    def row(a):
        return db[a, "0" if a in DETERMINISTIC else str(seed), w]

    def change(a, b):
        return 100 * (float(row(b)["cycles"]) / float(row(a)["cycles"]) - 1)

    # The cheaper path gets the label on exact ties. Separately test whether
    # Fast helped over NoPF and whether ML preserved that IPC on every fit.
    cycles = {a: float(row(a)["cycles"]) for a in PATHS}
    winner = min(cycles, key=cycles.get)
    fast = row("fast")
    return {
        "winner": winner,
        "tied_paths": sum(c == cycles[winner] for c in cycles.values()),
        "fast_vs_nopf": 100 * (number(fast, "ipc") / number(fast, "no_prefetch_ipc") - 1),
        "local": change("a_only", "fast"),
        "linked": change("b_only", "fast"),
        "full": change("root_broad", "fast"),
        "full_d32": change("root_broad", "conventional"),
        "d32": change("conventional", "fast"),
        "a_on_b": change("root_broad", "b_only"),
        "b_on_a": change("root_broad", "a_only"),
    }


def classify(db):
    records, byseed, grouped = [], [], []
    for w in (*GRAPH, *TARGETS):
        fits = [route(db, w, s) for s in SEEDS]
        first = fits[0]["winner"]
        sub = {"design": "cnn", "suite": collection(w), "window": w}
        byseed.extend(dict(**sub, seed=s, **r) for r, s in zip(fits, SEEDS, strict=True))
        row = dict(
            **sub,
            discovery=PATHS[first],
            reproduced=sum(r["winner"] == first for r in fits[1:]),
            tied_best_fits=sum(r["tied_paths"] > 1 for r in fits),
            fast_faster_than_nopf=fits[0]["fast_vs_nopf"] > 0,
            full_no_slowdown=all(r["full"] >= 0 for r in fits),
            full_wins=sum(r["full"] > 0 for r in fits),
            full_losses=sum(r["full"] < 0 for r in fits),
            full_wins_d32=sum(r["full_d32"] > 0 for r in fits),
        )
        row["group"] = PATHS[first] if row["reproduced"] == len(fits) - 1 else "Mixed"
        for k in fits[0]:
            if k in ("winner", "tied_paths"):
                continue
            values = [r[k] for r in fits]
            row[k] = mean(values)
            row[k + "_sd"] = stdev(values)
            row[k + "_min"] = min(values)
            row[k + "_max"] = max(values)
        records.append(row)
    for suite in ("graph", "numerical", "validation"):
        for group in PATHS.values():
            subset = [
                r["window"] for r in records if r["suite"] == suite and r["discovery"] == group
            ]
            if not subset:
                continue
            for a in (*PATHS, "conventional"):
                trials = []
                for s in SEEDS[1:]:
                    f = [db["fast", "0", w] for w in subset]
                    probe = [db[a, "0" if a in DETERMINISTIC else str(s), w] for w in subset]
                    speed = geometric_mean(
                        float(x["ipc"]) / float(y["ipc"]) for x, y in zip(probe, f, strict=True)
                    )
                    delta = sum(
                        float(x["cycles"]) - float(y["cycles"])
                        for x, y in zip(probe, f, strict=True)
                    )
                    trials.append((100 * (speed - 1), delta))
                grouped.append(
                    {
                        "design": "cnn",
                        "suite": suite,
                        "discovery": group,
                        "arm": a,
                        "windows": len(subset),
                        "validation_fits": len(trials),
                        "ipc_vs_fast": mean(t[0] for t in trials),
                        "ipc_sd": stdev(t[0] for t in trials),
                        "elapsed_vs_fast": mean(t[1] for t in trials),
                    }
                )
    write(OUT / "routing_by_seed.csv", byseed)
    write(OUT / "routing.csv", records)
    write(OUT / "grouped.csv", grouped)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    opts = p.parse_args()
    if not opts.summary_only:
        audit(opts.pilot, opts.jobs)
    if not opts.pilot:
        results = data()
        window_results(results)
        classify(results)
