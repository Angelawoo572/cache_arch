"""Pool complete live runs, keeping simulated seed pairs and controls distinct."""

import json
from statistics import geometric_mean, mean, stdev

from online_probes import SEEDS, tasks
from online_runs import (
    CONFIGS,
    CONTROLS,
    REPORT,
    STUDY,
    arms,
    digest,
    request,
    run,
    windows,
    write,
)

COUNTERS = [
    "issued_stride",
    "issued_spp",
    "issued_btu",
    "used_btu",
    "late_btu",
    "unused_btu",
    "xlat_hits",
    "xlat_misses",
    "xlat_rejected",
    "xlat_faults",
    "xlat_busy",
    "pressure_samples",
    "full_l2_samples",
    "in_service_l2_sum",
    "btu_q_sum",
    "spp_q_sum",
    "l2_mshr_blocked_cycles",
    "l2_demand_misses",
    "l3_demand_misses",
    "learned_a_evaluated",
    "learned_a_allowed",
    "learned_b_evaluated",
    "learned_b_allowed",
    "learned_macs",
    "learned_busy",
    "learned_queue_drops",
    "learned_mac_drops",
    "learned_a_write_drops",
    "learned_feedback_overflow",
    "budget_denied_polls",
    "jobs_full",
    "issue_full",
    "expired",
    "reads",
    "learned_decision_drops",
    "learned_feedback_conflicts",
    "learned_history_drops",
    "learned_local_sent",
    "learned_roots_sent",
    "learned_children_sent",
    "learned_use_local",
    "learned_use_root",
    "learned_use_child",
    "learned_link_drops",
]


def jobset():
    for w in windows():
        for a in arms():
            for i, s in enumerate(SEEDS):
                if a in CONTROLS and i:
                    continue
                folder = CONFIGS if i == 0 else CONFIGS / str(s)
                job = request(w, a, 250000, 1000000, folder)
                tag = "short" if i == 0 else "short_" + str(s)
                yield 0 if a in CONTROLS else s, tag, job
    for s, job in tasks():
        yield s, "probe_" + str(s), job


def validate(row):
    a = row["arm"]
    assert row["roi_insts"] == 1000000 and row["warmup"] == 250000
    assert row["online_ticks"] == row["cycles"] * row["period"]
    assert row["stats_extra_insts"] >= 0
    assert row["pressure_samples"] > 0
    for field in ("l2_demand_misses", "l3_demand_misses", "l2_mshr_blocked_cycles"):
        assert row[field] is not None
    if a not in CONTROLS:
        assert (
            sum(row.get("learned_" + k + "_sent", 0) for k in ["local", "roots", "children"])
            == row["issued_btu"]
        )
        if a in ("block_b", "a_only"):
            assert not any(
                row.get("learned_" + k)
                for k in ("roots_sent", "children_sent", "b_allowed", "root_plans")
            )
        if a in ("block_a", "b_only", "b_open", "b_delta"):
            assert not any(
                row.get("learned_" + k) for k in ("local_sent", "local_plans", "a_allowed")
            )
    elif a == "fast":
        assert not row["issued_btu"]


def get(index, a, s, w):
    return index[a, 0 if a in CONTROLS else s, w]


def ratio(a, b):
    return 100 * (geometric_mean(a) / geometric_mean(b) - 1)


def metrics(index, a, s, group):
    rows = [get(index, a, s, w) for w in group]
    v = {k: sum(r.get(k) or 0 for r in rows) for k in COUNTERS}
    cycles = sum(r["cycles"] for r in rows)
    samples = v["pressure_samples"]
    ticks = sum(r["online_ticks"] for r in rows)
    out = {
        "ipc": geometric_mean(r["ipc"] for r in rows),
        "cycles": cycles,
        "ticks": ticks,
        "dram_bytes": sum(r["dram_bytes"] for r in rows),
        "dram_bytes_per_ki": geometric_mean(r["dram_bytes_per_ki"] for r in rows),
        "macs_per_cycle": v["learned_macs"] / cycles,
        "queue_drops_per_ki": 1000 * v["learned_queue_drops"] / sum(r["roi_insts"] for r in rows),
        "mean_controller_read_queue": mean(r["controller_avg_read_queue"] for r in rows),
        "mean_controller_write_queue": mean(r["controller_avg_write_queue"] for r in rows),
        "busy_pct": 100 * v["learned_busy"] / cycles,
        "l2_in_service": v["in_service_l2_sum"] / samples,
        "l2_full_pct": 100 * v["full_l2_samples"] / samples,
        "btu_queue": v["btu_q_sum"] / samples,
        "spp_queue": v["spp_q_sum"] / samples,
        "max_queue": max(r["max_queue"] for r in rows),
        "max_jobs": max(r["max_jobs"] for r in rows),
        **v,
    }
    for c in CONTROLS:
        base = [get(index, c, s, w) for w in group]
        out[f"cycles_saved_vs_{c}"] = sum(r["cycles"] for r in base) - cycles
        for metric, key in (("ipc", "ipc"), ("traffic", "dram_bytes_per_ki")):
            out[f"{metric}_vs_{c}"] = ratio([r[key] for r in rows], [r[key] for r in base])
        out[f"wins_vs_{c}"] = sum(r["ipc"] > b["ipc"] for r, b in zip(rows, base))
    return out


def summary(index, group):
    data = []
    records = []
    for a in sorted({k[0] for k in index}):
        if not all((a, 0 if a in CONTROLS else s, w) in index for s in SEEDS for w in group):
            continue
        samples = [0] if a in CONTROLS else SEEDS
        results = [metrics(index, a, s, group) for s in samples]
        for s, r in zip(samples, results):
            records.append({"arm": a, "seed": s, **r})
        row = {"arm": a, "replicates": len(results)}
        for key in results[0]:
            values = [r[key] for r in results]
            row[key] = mean(values)
            if key.startswith(("ipc", "traffic")):
                row[key + "_sd"] = stdev(values) if len(values) > 1 else 0
        data.append(row)
    return data, records


def pairing(index, group):
    pairs = [
        ("neural", a)
        for a in [
            "delta",
            "open_b",
            "block_b",
            "shared",
            "a_only",
            "b_only",
            "counts",
            "conv",
            "tcn",
        ]
    ] + [("b_only", "b_delta"), ("b_only", "b_open"), ("b_only", "block_a"), ("block_a", "neural")]
    for a, b in pairs:
        if not all((k, s, w) in index for s in SEEDS for k in (a, b) for w in group):
            continue

        def changes(key, first=a, second=b):
            def values(arm, s):
                return [index[arm, s, w][key] for w in group]

            return [ratio(values(first, s), values(second, s)) for s in SEEDS]

        d = changes("ipc")
        traffic = changes("dram_bytes_per_ki")
        yield {
            "a": a,
            "b": b,
            "ipc_pct": mean(d),
            "sd": stdev(d),
            "min": min(d),
            "max": max(d),
            "wins": sum(x > 0 for x in d),
            "traffic_pct": mean(traffic),
            "traffic_sd": stdev(traffic),
        }


def verify_machine(r, job):
    # Check what gem5 instantiated, including the weight descriptor and cap.
    d = STUDY / r["run"] / "m5out"
    part = (
        (d / "config.ini").read_text().split("[board.processor.cores.core.m9]\n")[1].split("\n[")[0]
    )
    ini = dict(line.split("=", 1) for line in part.splitlines() if "=" in line)
    args = job["args"]

    def value(key):
        return args[args.index("--" + key) + 1]

    info = json.loads((d / "run_info.json").read_text())
    for field in ("args", "checkpoint", "binary"):
        assert info[field] == value(field)
    assert r["period"] == 250
    assert info["prefetchers"]["l1d"] == "stride" and info["prefetchers"]["l2"] == "spp"
    assert ini["record_events"] == ini["trace_stride"] == "false"
    assert ini["budget"] == "2"
    for name, number in info["prefetchers"]["m9"].items():
        assert int(ini[name]) == number
    assert int(ini["start_inst"]) == r["warmup"] and int(ini["measure_insts"]) == r["roi_insts"]
    expected = "" if r["arm"] in CONTROLS else value("neural-config")
    assert ini["neural_config"] == expected
    r["descriptor"] = str(ini["neural_config"]).removeprefix(str(STUDY) + "/")
    r["stats_sha256"] = digest(d / "stats.txt")
    r["counters_sha256"] = digest(d / "m9.json")


def main():
    index = {}
    for s, tag, job in jobset():
        r = run(job, tag, summary_only=True)
        validate(r)
        verify_machine(r, job)
        key = (r["arm"], s, r["window"])
        assert key not in index
        index[key] = {"seed": s, **r}
    assert len({r["run"] for r in index.values()}) == len(index)
    assert sum(r.get("learned_b_evaluated", 0) for r in index.values() if r["arm"] == "block_b") > 0
    groups = {
        "all": windows(),
        "no_pr": [w for w in windows() if not w.startswith("gap_pr_")],
        "pointers": [w for w in windows() if w.split("_")[1] in ("bfs", "cc")],
        **{w: [w] for w in windows()},
    }

    def scoped(label, rows):
        return [{"scope": label, **r} for r in rows]

    by_seed = []
    means = []
    contrasts = []
    for label, subset in groups.items():
        rows, records = summary(index, subset)
        means.extend(scoped(label, rows))
        by_seed.extend(scoped(label, records))
        contrasts.extend(scoped(label, pairing(index, subset)))
    write(REPORT / "runs.csv", list(index.values()))
    write(REPORT / "means.csv", means)
    write(REPORT / "seeds.csv", by_seed)
    write(REPORT / "differences.csv", contrasts)
    print(len(index), "unique fixed-work runs")
    for r in means:
        if r["scope"] == "all":
            print(
                r["arm"],
                *(
                    round(r[k], 3)
                    for k in (
                        "ipc_vs_fast",
                        "ipc_vs_fast_sd",
                        "ipc_vs_conventional",
                        "traffic_vs_fast",
                    )
                ),
            )


if __name__ == "__main__":
    main()
