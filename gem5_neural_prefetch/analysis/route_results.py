"""Paired seed-level effects, live routing and load wait measurements."""

import argparse
from statistics import mean

from brain_results import change, group, means, number
from list_results import exact, key, pooled
from route_coverage import COHORTS
from route_trials import CONTROLS, OUT, load, read, write

ROUTING = [
    "a_candidates",
    "a_suppressed",
    "local_queries",
    "observed_declines",
    "temporal_writes",
    "declines_ready",
    "local_gate_busy",
    "local_ready",
    "local_gate_delay",
    "local_gate_macs",
    "rescue_a",
    "rescue_b",
    "rescue_b_filtered",
    "feedback_overflow",
    "child_queries",
    "child_denied",
    "child_macs",
    "child_busy",
    "mask_wait",
    "mask_expired",
    "mask_wait_cycles",
    "mask_keep",
    "mask_drop",
    "proposal_a",
    "proposal_root",
    "proposal_child",
    "cross_path",
    "same_path",
    "a_after_child",
    "a_after_root",
    "root_after_a",
    "child_after_a",
    "cross_same_trigger",
    "cross_tie",
    "cross_before_queue",
    "cross_queued",
    "cross_pending",
    "cross_resident",
    "queue_cross",
    "queue_same",
    "history_drops",
    "link_drops",
    "link_full",
]
COVER = [
    "original_misses",
    "reference_residual",
    "gained_from_residual",
    "gained_from_other",
    "timely",
    "late",
    "miss",
    "other",
    "gained",
    "lost",
    "net",
    "residual_now",
]
TOTAL = [
    "cycles",
    "load_commits",
    "load_fallback_returns",
    "load_missing_returns",
    "load_invalid_issue",
    "load_wait_count",
    "l2_miss_loads",
    "l2_miss_invalid",
    "duplicates",
    "present",
    "inflight",
    "used_stride",
    "used_spp",
    "late_stride",
    "late_spp",
]
INTERVALS = [
    "load_wait",
    "load_wait_roi",
    "load_wait_preissue",
    "load_wait_unsplit",
    "load_service_exposed",
    "load_service",
    "l2_miss_service",
    "l2_miss_busy",
    "l2_miss_parallel",
    "l2_miss_wait",
]


def ratio(x, y, scale=1):
    return scale * x / y if y else ""


def quality(issues, used, late):
    return {
        "accuracy": ratio(used, issues, 100),
        "timeliness": ratio(used, used + late, 100),
        "match": ratio(used + late, issues, 100),
    }


def summarize(items, cov):
    def total(k):
        return sum(number(r, k) for r in items)

    def fraction(a, b):
        return ratio(total(a), total(b), 100)

    (period,) = {int(r["period"]) for r in items}
    out = pooled(items)
    out.update({k: total("learned_" + k) for k in ROUTING})
    out.update({k: total(k) for k in TOTAL})
    out.update({k + "_cycles": total(k + "_ticks") / period for k in INTERVALS})
    out.update(
        wait_pct=fraction("load_wait_roi_ticks", "online_ticks"),
        visible_pct=fraction("load_service_exposed_ticks", "load_service_ticks"),
        busy_miss_pct=fraction("l2_miss_busy_ticks", "online_ticks"),
        parallel_when_busy=fraction("l2_miss_parallel_ticks", "l2_miss_busy_ticks"),
        mlp=ratio(total("l2_miss_service_ticks"), total("l2_miss_busy_ticks")),
        l2_miss_peak=max(number(r, "l2_miss_peak") for r in items),
        l2_miss_retired_latency=ratio(out["l2_miss_service_cycles"], out["l2_miss_loads"]),
        l1d_blocked_ki=mean(number(r, "l1d_mshr_blocked_cycles_per_ki") for r in items),
        list_grant_pct=fraction("learned_list_granted", "learned_list_scored"),
        local_delay=ratio(out["local_gate_delay"], out["local_ready"]),
        child_deny_pct=fraction("learned_child_denied", "learned_child_queries"),
        cross_pct=ratio(
            out["cross_path"], sum(out["proposal_" + k] for k in ("a", "root", "child")), 100
        ),
        **quality(out["issued_btu"], out["used_btu"], out["late_btu"]),
    )
    all_q = quality(
        *(
            sum(total(k + "_" + unit) for unit in ("stride", "spp", "btu"))
            for k in ("issued", "used", "late")
        )
    )
    out.update({"all_" + k: v for k, v in all_q.items()})

    def count(k):
        return sum(number(cov[key(r)], k) for r in items)

    out.update({k: count(k) for k in COVER})
    assert out["net"] == out["gained"] - out["lost"]
    out["coverage"] = ratio(out["timely"], out["original_misses"], 100)
    out["gap_coverage"] = ratio(out["gained_from_residual"], out["reference_residual"], 100)
    if items[0]["arm"] not in CONTROLS:
        for base in ("b_only", "shadow", "original", "new_b", "new_shadow"):
            if not cov[key(items[0])].get(base + "_strict_open"):
                continue
            for field in ("strict_open", "strict_gain", "added", "lost"):
                k = base + "_" + field
                out[k] = count(k)
    return out


def scopes(runs):
    yield "all", runs
    for skip in ("pr", "bc", "bfs", "bfs_cc"):
        yield "no_" + skip, [r for r in runs if r["window"].split("_")[1] not in skip.split("_")]
    for r in runs:
        yield r["window"], [r]


def effects(arms):
    pairs = [
        ("shadow", "b_only", "reserve A without issuing"),
        ("original", "shadow", "enable local packets"),
        ("original", "b_only", "enable all of A"),
        ("source", "original", "split rescue credit"),
    ]
    if "neural_child" in arms:
        a = load("address.json")["arm"]
        if "address" in arms:
            pairs.append(("address", "source" if a != "position_mixed" else "original", "refit A"))
            a = "address"
        gate = "pooled_root" if load("gate.json")["settings"]["pool"] else "local_gate"
        pairs.extend(
            [
                ("local_gate", a, "fresh local gate"),
                ("pooled_root", "local_gate", "pool root need"),
                ("charged", gate, "charge for scoring every child"),
                ("neural_child", "charged", "apply child scores"),
                ("neural_child", gate, "score and gate children"),
                ("history", gate, "gate on recent need"),
                ("neural_child", "history", "learned vs history"),
                ("neural_child", "original", "redesign vs original"),
                ("neural_child", "cold", "observe declined queries"),
            ]
        )
        if "pooled_child" in arms:
            pairs.append(("pooled_child", "neural_child", "pool root with child gating"))
        if "new_b" in arms:
            split, mixed = ("neural_child", "other_credit")
            if not load("policy.json")["arms"]["neural_child"].get("separate"):
                split, mixed = mixed, split
            pairs.extend(
                [
                    ("new_b", "b_only", "new B in isolation"),
                    ("new_shadow", "new_b", "reserve new A without issuing"),
                    ("neural_child", "new_shadow", "enable new local packets"),
                    ("neural_child", "new_b", "enable all of new A"),
                    (split, mixed, "split credit with new gates"),
                ]
            )
        if "attention" in arms:
            pairs.extend(
                [
                    ("pool_legacy", "original", "pool need with the old gate"),
                    ("pooled_root", "pool_legacy", "learn local activation with pooling fixed"),
                    ("cnn", "neural_child", "refit spatial CNN at matched deadlines"),
                    ("same_cost", "cnn", "charge CNN for attention latency"),
                    ("attention", "same_cost", "compare refitted heads at matched runtime cost"),
                    ("attention", "cnn", "net effect of temporal attention"),
                    ("attention_pool", "pooled_root", "replace A under the selected root gate"),
                    ("lean_cnn", "cnn", "swap to the smaller gate before the spatial CNN"),
                    ("lean_attention", "attention", "swap to the smaller gate before attention"),
                    ("lean_attention", "lean_cnn", "attention behind the smaller gate"),
                ]
            )
        if "transfer" in arms:
            pairs.append(("transfer", "neural_child", "omit one program from both gates"))
    return pairs


def compare(rows):
    arms = {r["arm"] for r in rows}
    index = {(r["arm"], r["seed"], r["scope"]): r for r in rows}
    diffs = []
    for a, b, name in effects(arms):
        for (arm, s, scope), r in index.items():
            if arm != a:
                continue
            old = index[b, s, scope]
            measurements = {k: 100 * (r[k] / old[k] - 1) for k in ("ipc", "dram_ki")}
            for k in (
                "cycles",
                "load_wait_roi_cycles",
                "load_service_exposed_cycles",
                "l2_miss_busy_cycles",
                "mlp",
                "net",
                "gained",
                "lost",
                "gained_from_residual",
                "issued_btu",
                "local_sent",
                "roots_sent",
                "children_sent",
                "macs",
                "decision_drops",
                "list_granted",
                "mask_drop",
            ):
                measurements[k] = r[k] - old[k]
            diffs.append(dict(change=name, arm=a, base=b, seed=s, scope=scope, **measurements))
    write(OUT / "effects_by_seed.csv", diffs)
    measures = list(diffs[0])[5:]
    averages = list(means(diffs, ["change", "arm", "base", "scope"], measures))
    for row in averages:
        row["positive_seeds"] = sum(
            d["ipc"] > 0
            for d in diffs
            if d["change"] == row["change"] and d["scope"] == row["scope"]
        )
    write(OUT / "effects.csv", averages)


def paired_wait(record, subset, cov):
    # Cohorts change with each seed. Never infer per-packet saved cycles.
    for k in COHORTS:
        count = sum(int(cov[key(r)][k]) for r in subset)
        t = {
            c: sum(float(cov[key(r)][k + "_" + c + "_cycles"]) for r in subset)
            for c in ("fast", "d32", "arm")
        }
        yield {
            **record,
            "cohort": k,
            "loads": count,
            **{c + "_cycles": v for c, v in t.items()},
            **{c + "_per_load": ratio(v, count) for c, v in t.items()},
            "vs_fast_cycles": t["arm"] - t["fast"],
            "vs_d32_cycles": t["arm"] - t["d32"],
        }


def summary(phases):
    runs = []
    coverage = []
    audit = []
    for p in phases:
        runs.extend(read(OUT / (p + ".csv")))
        for r in read(OUT / (p + "_coverage.csv")):
            if p == "paired" and r["arm"] == "neural_child":
                (before,) = [x for x in coverage if key(x) == key(r)]
                assert all(before[k] == v for k, v in r.items() if k in before and before[k])
                before.update({k: v for k, v in r.items() if k.startswith("new_")})
            else:
                coverage.append(r)
        audit.extend(read(OUT / (p + "_audit.csv")))
    refs, cov, checks = map(exact, (runs, coverage, audit))
    assert set(refs) == set(cov) == set(checks)
    if "held" in phases:
        # The revised binary adds passive observation modes. Compare its old
        # mode against the first build before accepting a cross-build result.
        old = exact(read(OUT / "bank_audit.csv"))
        newer = read(OUT / "watch_audit.csv")
        for r in newer:
            if r["arm"] == "regression":
                base = old["original", r["seed"], r["window"]]
                assert all(base[k] == r[k] for k in ("wait_sha256", "counters"))
        old_programs = set(r["executable"] for r in read(OUT / "control_audit.csv"))
        follow_programs = set(r["executable"] for r in newer)
        assert len(old_programs) == len(follow_programs) == 1
        prior = set(exact(read(OUT / "control_audit.csv")))
        later = set()
        if "attention" in phases:
            later = set(exact(read(OUT / "attention_audit.csv")))
            latest = {r["executable"] for r in read(OUT / "attention_early_audit.csv")}
            assert len(latest) == 1
            edges = exact(read(OUT / "edges_audit.csv"))
            arm = load("policy.json")["neural_child"]
            for r in read(OUT / "attention_early_audit.csv"):
                if r["arm"] == "repeat":
                    base = edges[arm, r["seed"], r["window"]]
                    assert all(base[k] == r[k] for k in ("wait_sha256", "counters"))
        for k, r in checks.items():
            assert r["executable"] in (
                old_programs if k in prior else latest if k in later else follow_programs
            )
    for k, r in refs.items():
        assert checks[k]["manifest"][:16] == r["run"].split("/")[-1]
        r.update(checks[k])
    data = []
    times = []
    for (a, s), items in group(runs, "arm", "seed").items():
        for scope, part in scopes(items):
            ident = {"arm": a, "scope": scope, "seed": s}
            row = dict(**ident, windows=len(part), **summarize(part, cov))
            partition = list(paired_wait(ident, part, cov))
            assert abs(sum(x["arm_cycles"] for x in partition) - row["load_wait_cycles"]) < 1e-5
            times.extend(partition)
            for b in ("fast", "conventional", "original", "b_only"):
                if s == "0" and b not in CONTROLS:
                    continue
                matched = [refs[b, "0" if b in CONTROLS else s, r["window"]] for r in part]
                row["ipc_vs_" + b] = change(part, matched, "ipc")
                row["dram_vs_" + b] = change(part, matched, "dram_bytes_per_ki")
                row["wins_vs_" + b] = sum(
                    float(r["ipc"]) > float(t["ipc"]) for r, t in zip(part, matched, strict=True)
                )
                row["cycles_vs_" + b] = row["cycles"] - sum(float(r["cycles"]) for r in matched)
                row["wait_vs_" + b] = row["load_wait_roi_cycles"] - sum(
                    int(r["load_wait_roi_ticks"]) / int(r["period"]) for r in matched
                )
            data.append(row)
    write(OUT / "seeds.csv", data)
    measures = list(dict.fromkeys(k for r in data for k in r if k not in ("arm", "scope", "seed")))
    summaries = list(means(data, ["arm", "scope"], measures))
    write(OUT / "summary.csv", [r for r in summaries if not r["scope"].startswith("gap_")])
    write(OUT / "windows.csv", [r for r in summaries if r["scope"].startswith("gap_")])
    write(OUT / "wait_by_seed.csv", times)
    write(OUT / "wait.csv", list(means(times, ["arm", "scope", "cohort"], list(times[0])[4:])))
    compare(data)
    for r in summaries:
        if r["scope"] == "all":
            print(
                r["arm"],
                *(
                    round(r[k], 4)
                    for k in (
                        "ipc_vs_fast",
                        "ipc_vs_conventional",
                        "gap_coverage",
                        "mlp",
                        "wait_vs_fast",
                    )
                ),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--through",
        choices=["control", "held", "transfer", "paired", "attention"],
        default="paired",
    )
    opt = cli.parse_args()
    phases = ["control", "held", "transfer", "paired", "attention"]
    summary(phases[: phases.index(opt.through) + 1])
