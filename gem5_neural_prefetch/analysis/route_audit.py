"""Validate fixed work, load identities, measured wait and counter conservation."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from list_results import exact, key, verify
from route_trials import (
    CONTROLS,
    LISTS,
    OUT,
    ROOT,
    SEEDS,
    STUDY,
    choices,
    load,
    read,
    windows,
    write,
)
from trace_io import read_trace


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(row, warmup=5_000_000, measure=20_000_000):
    ident = {k: row[k] for k in ("arm", "seed", "window")}
    path = STUDY / row["run"]
    body = (path / "complete.json").read_bytes()
    job = json.loads(body)
    assert (
        digest(body)[:16] == path.name
        and row["window"] == job["window"]
        and row["arm"] == job["arm"]
    )
    assert job["outcomes"] == "head_wait_and_private"
    for name, signature in job["sha256"].items():
        assert digest(Path(name).read_bytes()) == signature, name
    for name, signature in job["inputs"].items():
        st = Path(name).stat()
        assert [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino] == signature, name
    d = path / "m5out"
    counters = (d / "m9.json").read_bytes()
    numbers = json.loads(counters)
    if "learned_rank_changed" not in row:
        numbers.pop("learned_rank_changed", None)
    for k, n in numbers.items():
        assert int(row[k]) == n
    values = (d / "stats.txt").read_bytes()
    for segment in values.decode().split("Begin Simulation Statistics")[1:]:
        if "End Simulation Statistics" not in segment:
            continue
        stats = {v[0]: v[1] for line in segment.splitlines() if len(v := line.split()) >= 2}
        if float(stats["simInsts"]) >= int(row["roi_insts"]):
            break
    else:
        raise ValueError(path)
    assert int(stats["simInsts"]) == int(row["stats_instructions"])
    fields = {}
    for l in ("l2", "l3"):
        prefix = "board.cache_hierarchy." + l + "."
        fields[l + "_replacements_ki"] = (
            1000 * float(stats[prefix + "replacements"]) / float(stats["simInsts"])
        )
        fields[l + "_demand_miss_cycles"] = float(
            stats[prefix + "demandAvgMissLatency::total"]
        ) / float(row["period"])

    def val(k):
        return int(row.get(k) or 0)

    imp = row["arm"].startswith("imp") and row["arm"][3:].isdigit()
    if imp or row["arm"] in CONTROLS:
        assert val("warmup") == warmup and val("roi_insts") == measure
        assert val("online_ticks") == val("period") * float(row["cycles"])
        assert math.isclose(float(row["ipc"]) * float(row["cycles"]), val("roi_insts"))
    else:
        verify(row, measure, warmup)
    assert val("load_commits") == sum(
        val("load_" + k + "_returns") for k in ("cache", "fallback", "missing")
    )
    assert 0 <= val("l2_miss_parallel_ticks") <= val("l2_miss_busy_ticks") <= val("online_ticks")
    assert 0 <= val("l2_miss_wait_ticks") <= val("l2_miss_busy_ticks")
    assert val("load_wait_roi_ticks") == sum(
        val(k)
        for k in (
            "load_wait_preissue_ticks",
            "load_wait_unsplit_ticks",
            "load_service_exposed_ticks",
        )
    )
    assert val("load_wait_roi_ticks") <= val("online_ticks")
    if imp:
        assert val("seed") == 0 and val("learned_macs") == val("learned_local_sent") == 0
        assert val("issued_btu") == val("learned_roots_sent") + val("learned_children_sent")
    elif row["arm"] not in CONTROLS:
        assert val("learned_loads") == val("load_commits")
        assert val("learned_queue_same") + val("learned_queue_cross") <= val("duplicates")
        assert val("learned_cross_path") <= sum(
            val("learned_proposal_" + k) for k in ("a", "root", "child")
        )
        assert val("learned_local_gate_macs") + val("learned_child_macs") <= val(
            "learned_mac_indicator"
        )
        assert val("learned_child_denied") <= val("learned_child_queries")
        if row["arm"] in ("shadow", "probe", "new_shadow"):
            assert val("learned_a_suppressed") == val("learned_a_candidates") and not val(
                "learned_local_sent"
            )
    return {
        **ident,
        **fields,
        "manifest": digest(body),
        "counters": digest(counters),
        "stats": digest(values),
        "executable": job["gem5"],
    }


def sample(row, warmup=5_000_000, measure=20_000_000):
    r = validate(row, warmup, measure)
    d = STUDY / row["run"] / "m5out"
    n = int(row["load_commits"])
    wait = read_trace(d / "head_wait.bin", "<u8")
    assert len(wait) == n
    assert int(wait.sum()) == int(row["load_wait_ticks"])
    r["wait_sha256"] = digest(wait)
    return r


def check(rowset, phase):
    if phase in ("capacity_early", "capacity"):
        import route_capacity

        arms = route_capacity.choices(phase)
    elif phase in ("adaptive_early", "adaptive"):
        import route_adaptive

        arms = route_adaptive.choices(phase)
    elif phase in ("position_early", "position"):
        import route_position

        arms = route_position.choices(phase)
    elif phase in ("lead_early", "lead", "advance_early", "advance"):
        import route_lead

        arms = route_lead.choices(phase)
    else:
        arms = ("transfer",) if phase == "transfer" else choices(phase)
    late = phase in (
        "held",
        "control",
        "transfer",
        "paired",
        "attention",
        "lead",
        "advance",
        "position",
        "adaptive",
        "capacity",
    )
    matrix = {
        (a, str(s), w if late else w.split("__")[0] + "__o0")
        for a in arms
        for s in ([0] if a in CONTROLS else SEEDS if late else SEEDS[:1])
        for w in windows()
    }
    assert matrix == set(exact(rowset))
    if phase in ("lead_early", "advance_early", "position_early", "adaptive_early"):
        prior = exact(read(OUT / "watch.csv"))
        arm = load("observation.json")["arm"]
        original = (
            route_lead.name(*route_lead.baseline())
            if phase == "lead_early"
            else ("repeat_root" if phase == "advance_early" else "repeat_" + phase.split("_")[0])
        )
        for r in rowset:
            if r["arm"] == original:
                base = prior[arm, r["seed"], r["window"]]
                assert all(
                    int(base[k]) == int(r[k])
                    for k in ("online_ticks", "load_wait_roi_ticks", "dram_bytes", "learned_macs")
                )
    if phase == "attention_early":
        prior = exact(read(OUT / "edges.csv"))
        arm = load("policy.json")["neural_child"]
        for r in rowset:
            if r["arm"] != "repeat":
                continue
            old = prior[arm, r["seed"], r["window"]]
            assert all(
                int(r.get(k) or 0) == int(old.get(k) or 0)
                for k in (
                    "online_ticks",
                    "dram_bytes",
                    "issued_btu",
                    "used_btu",
                    "learned_macs",
                    "load_wait_roi_ticks",
                    "l2_miss_service_ticks",
                )
            )
    if phase in ("bank", "control", "watch"):
        controls = exact(read(ROOT / "control.csv"))
        previous = exact(read(LISTS / ("later.csv" if late else "price.csv")))
        for row in rowset:
            arm, s, w = key(row)
            if arm in CONTROLS:
                ref = controls[arm, s, w]
            elif arm in ("original", "regression"):
                ref = previous[("l2" if late else "broad"), s, w]
            elif arm == "b_only":
                ref = previous["toggle_a", s, w]
            else:
                continue
            for k in (
                "online_ticks",
                "issued_btu",
                "used_btu",
                "late_btu",
                "issued_stride",
                "issued_spp",
                "dram_bytes",
                "learned_macs",
            ):
                assert int(row.get(k) or 0) == int(ref.get(k) or 0), (
                    arm,
                    s,
                    w,
                    k,
                    row.get(k),
                    ref.get(k),
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase")
    cli.add_argument("--jobs", type=int, default=4)
    opts = cli.parse_args()
    rows = read(OUT / (opts.phase + ".csv"))
    check(rows, opts.phase)
    with ProcessPoolExecutor(opts.jobs) as pool:
        checked = list(pool.map(sample, rows))
    assert len(set(r["executable"] for r in checked)) == 1
    if opts.phase == "advance_early":
        reference = exact(read(OUT / "watch_audit.csv"))
        arm = load("observation.json")["arm"]
        for r in checked:
            if r["arm"] == "repeat_root":
                base = reference[arm, r["seed"], r["window"]]
                assert r["wait_sha256"] == base["wait_sha256"]
    write(OUT / (opts.phase + "_audit.csv"), checked)
    print(opts.phase, len(checked), "checked")


if __name__ == "__main__":
    main()
