"""Pair additional transfer windows with Tacoma's own Fast and NoPF runs.

The eight graph controls are the eight verified observations from the
replica study. New Fast captures of the two numerical kernels and four
regular streams retain return-value hashes. Each live comparison checks
the PC and byte address at every committed load on the local NoPF stream.
"""
import argparse
from types import SimpleNamespace
import hashlib
import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, mean, stdev

import numpy as np

from compact_extra_inputs import (ALL, GRAPH, NUMERIC, RAW, ROOT, OUT, REPLICA,
                                  SEEDS, fast, length, name, online, read, setup)
from compact_extra_live import execute
from np_streams import Capture
from np_join import run_info
from restore_inputs import reference
from temporal_live import checked, report
from transfer_links import load


def suite(w):
    return "graph" if w in GRAPH else "numerical" if w in NUMERIC else "regular"


def controls(w):
    folder = ROOT / "raw/runs" / (w + "__nopf")
    counts = Capture(folder / "capture").counts
    info = run_info(folder)
    warm, insts = length(w)
    assert info["arm"] == "nopf" and info["warmup_instructions"] == warm
    assert info["measured_instructions"] == insts
    assert counts["instructions_before_window"] == warm
    assert counts["instructions_at_finish"] == warm + insts
    period = info["clock_period_ticks"]
    cycles = (counts["finish_tick"] - counts["enable_tick"]) / period
    base = fast(w)
    fdir = ROOT / base["run"]
    finfo = run_info(fdir)
    for k in ("binary", "checkpoint", "clock_period_ticks", "caches", "o3_sizes"):
        assert info[k] == finfo[k], (w, k)
    argv = shlex.split(info["args"])
    if w in GRAPH:
        graph = argv.index("-f") + 1
        argv[graph] = str(ROOT.parent / argv[graph])
    assert argv == shlex.split(finfo["args"]), w
    stamp = online.digest(fdir / "complete.json")
    binary = online.digest(ROOT.parent / online.REGISTRY[name(w)]["binary"])
    if w in GRAPH:
        ident, original = reference(w)
        ctl, = [r for r in read(REPLICA / "inputs.csv") if r["window"] == w]
        historical, = [r for r in read(ROOT / "measurement/triggers/extraction.csv")
                       if r["window"] == w]
        audit, = [r for r in read(REPLICA / "observe_audit.csv")
                  if r["window"] == w and r["arm"] == "fast"]
        assert stamp == audit["manifest"] and binary == ctl["binary_sha256"]
        # The two BFS windows historically differ in returned values across arms.
        # Preserve the observed status. No archived value is replayed by the predictor.
        fast_values = historical["fast_value_hash"]
        assert int(ctl["same_values"]) == int(counts["load_value_hash"] == fast_values)
        assert counts["v1_address_hash"] == ctl["v1_address_hash"] == historical["v1_address_hash"]
        value_ref = "archived Fast capture"
    else:
        trace = load(w)
        ident = np.column_stack((trace.pc.view("u8"), trace.va.view("u8")))
        original = trace.miss
        ctl = Capture(RAW / "fast" / name(w)).counts
        for k in ("committed_loads", "load_value_hash", "v1_address_hash"):
            assert counts[k] == ctl[k], (w, k)
        assert (ctl["finish_tick"] - ctl["enable_tick"]) / period == base["cycles"]
        fast_values = ctl["load_value_hash"]
        value_ref = "Tacoma Fast capture"
    assert len(ident) == counts["committed_loads"] == len(original)
    before, pending = checked(base, SimpleNamespace(period=period), ident)
    control = dict(window=w, name=name(w).removeprefix("micro_").removeprefix("gap_"),
                   suite=suite(w), warmup=warm, roi_insts=insts, period=period,
                   load_commits=len(ident), original_misses=int(original.sum()),
                   nopf_cycles=cycles, nopf_ipc=insts/cycles,
                   fast_cycles=base["cycles"], fast_ipc=base["ipc"],
                   fast_ipc_vs_nopf_pct=100 * (cycles/base["cycles"] - 1),
                   fast_timely=int(np.count_nonzero(original & (before == 0))),
                   fast_rob_pending=base["rob_pending"], fast_dram_bytes_per_ki=base["dram_bytes_per_ki"],
                   binary_sha256=binary, original_sha256=hashlib.sha256(original).hexdigest(),
                   v1_address_hash=counts["v1_address_hash"], load_value_hash=counts["load_value_hash"],
                   value_ref=value_ref, fast_value_hash=fast_values,
                   same_values=int(counts["load_value_hash"] == fast_values),
                   fast_run=base["run"], fast_manifest=stamp,
                   nopf_run=str(folder.relative_to(ROOT)))
    print(w, len(ident), "control loads", int(original.sum()), "misses", flush=True)
    return control, ident, original, base, before, pending


def pair(w):
    c, ident, original, base, before, pending = controls(w)
    baseline = json.loads((ROOT / base["run"] / "complete.json").read_text())
    common = {k: v for k, v in baseline["inputs"].items() if k != baseline["gem5"]}
    rows = []
    for seed in SEEDS:
        r = execute(w, seed, summary=True)
        path = ROOT / r["run"]
        spec = json.loads((path / "complete.json").read_text())
        assert {k: v for k, v in spec["inputs"].items() if k != spec["gem5"]} == common
        for k in ("mode", "warmup", "measure", "hold", "outcomes", "rob_and_fills"):
            assert spec[k] == baseline[k], (w, k)
        after, new = checked(r, SimpleNamespace(period=c["period"]), ident)
        data = report(r, base, after, before, original, new, pending)
        for k in ("gained", "lost"):
            data[k + "_fast_pending"] = data.pop(k + "_b_pending")
        data["dram_vs_fast_pct"] = data.pop("dram_vs_b_pct")
        data["ipc_vs_fast_pct"] = data.pop("ipc_vs_b_pct")
        assert data["roi_insts"] == c["roi_insts"] and data["reference_timely"] == c["fast_timely"]
        data.update(c)
        data["ipc_vs_nopf_pct"] = 100 * (c["nopf_cycles"] / r["cycles"] - 1)
        data["manifest"] = online.digest(path / "complete.json")
        data.update({k: v for k, v in r.items() if k.startswith(("learned_cmp_", "learned_query_",
                                                                "learned_compact_"))})
        # gem5 omits the event counter when this run made no MAC reservations.
        if "learned_macs" not in r:
            assert not any(v for k, v in r.items() if k.startswith("learned_mac_")), w
        data["learned_macs"] = r.get("learned_macs", 0)
        for k in ("xlat_faults", "controller_avg_write_queue",
                  "l1d_mshr_blocked_cycles_per_ki", "dtb_rdMisses", "dtb_rdAccesses"):
            data[k] = r[k]
        for k in ("issued", "used", "late"):
            data["fast_" + k] = sum(base[k + "_" + s] for s in ("stride", "spp", "btu"))
        rows.append(data)
    print(w, len(rows), "system runs verified", flush=True)
    return c, rows


def aggregate(label, rows):
    def total(k):
        return sum(float(r[k]) for r in rows)

    def pct(a, b):
        return 100 * a / b if b else ""

    names = {r["window"] for r in rows}
    assert len(rows) == len(SEEDS) * len(names)
    result = dict(group=label, windows=len(names), runs=len(rows),
                  ipc=geometric_mean(r["ipc"] for r in rows),
                  fast_ipc=geometric_mean(r["fast_ipc"] for r in rows),
                  nopf_ipc=geometric_mean(r["nopf_ipc"] for r in rows))
    for base in ("fast", "nopf"):
        def ratios(items):
            return [r[base + "_cycles"] / r["cycles"] for r in items]

        fits = [geometric_mean(ratios(r for r in rows if r["seed"] == s)) for s in SEEDS]
        assert all(len(ratios(r for r in rows if r["seed"] == s)) == len(names) for s in SEEDS)
        result["ipc_vs_" + base + "_pct"] = 100 * (geometric_mean(fits) - 1)
        result["sd_vs_" + base + "_pp"] = 100 * stdev(fits)
        result["wins_vs_" + base] = sum(q > 1 for q in ratios(rows))
        result["ties_vs_" + base] = sum(q == 1 for q in ratios(rows))
    result.update(accuracy=pct(total("useful"), total("issued")),
                  fast_accuracy=pct(total("fast_used"), total("fast_issued")),
                  timeliness=pct(total("useful"), total("useful") + total("late_issues")),
                  fast_timeliness=pct(total("fast_used"), total("fast_used") + total("fast_late")),
                  coverage=pct(total("timely"), total("original_misses")),
                  fast_coverage=pct(total("fast_timely"), total("original_misses")),
                  macs_per_load=total("learned_macs") / total("load_commits"),
                  pooled_dram_vs_fast_pct=pct(total("dram_bytes_per_ki") - total("fast_dram_bytes_per_ki"),
                                              total("fast_dram_bytes_per_ki")))
    for k in ("issued gained lost net cycles_saved pending_saved original_misses "
              "xlat_misses xlat_faults xlat_rejected jobs_full issue_full").split():
        result[k] = total(k)/len(SEEDS)
    for k in ("l1d_mshr_blocked_cycles_per_ki", "l2_mshr_blocked_cycles_per_ki",
              "l3_mshr_blocked_cycles_per_ki", "controller_avg_read_queue", "controller_avg_write_queue"):
        result[k] = mean(r[k] for r in rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--controls-only", action="store_true")
    args = p.parse_args()
    setup()
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.controls_only:
            refs = list(pool.map(lambda w: controls(w)[0], ALL))
            online.write(OUT / "controls.csv", refs)
        else:
            batches = list(pool.map(pair, ALL))
            rows = [r for _, batch in batches for r in batch]
            assert len(set(r["run"] for r in rows)) == len(rows)
            for s in SEEDS:
                assert len({r["model_sha256"] for r in rows if r["seed"] == s}) == 1
            groups = [(w, [r for r in rows if r["window"] == w]) for w in ALL]
            groups += [(g, [r for r in rows if r["suite"] == g])
                       for g in ("graph", "numerical", "regular")]
            groups += [("all_extra", rows)]
            online.write(OUT / "controls.csv", [c for c, _ in batches])
            online.write(OUT / "live.csv", rows)
            online.write(OUT / "summary.csv", [aggregate(g, selected) for g, selected in groups])
