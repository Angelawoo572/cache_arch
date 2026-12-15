"""Compute paired performance at fixed work. No simulation output is silently dropped."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import geometric_mean as geo
from statistics import mean, stdev

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY / "measurement/brain"
sys.path.insert(0, str(STUDY / "sim"))
from brain_runs import SEEDS, variants
from online_runs import CONTROLS, windows, write


def rows(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def number(row, k):
    return float(row.get(k) or 0)


def group(records, *keys):
    table = defaultdict(list)
    for r in records:
        table[tuple(r[k] for k in keys)].append(r)
    return table


def ratio(arm, ref):
    return 100 * (arm / ref - 1)


def change(data, refs, key):
    return ratio(geo(number(r, key) for r in data), geo(number(r, key) for r in refs))


def mean_sd(data):
    return mean(data), stdev(data) if len(data) > 1 else 0.0


def validate(records, phase):
    arms = {a: [0] for a in CONTROLS}
    if phase == "full":
        arms.update(joint=SEEDS, closest=SEEDS, transfer=SEEDS, b_only=SEEDS)
    else:
        arms.update({a: SEEDS for a in variants()})
    ids = {(a, str(s), w) for a, seeds in arms.items() for s in seeds for w in windows()}
    keys = group(records, "arm", "seed", "window")
    assert set(keys) == ids and len(keys) == len(records), (phase, set(keys) ^ ids)
    for r in records:
        assert int(r["roi_insts"]) == (20000000 if phase == "full" else 1000000)
        assert int(r["warmup"]) == (5000000 if phase == "full" else 250000)
        assert isclose(float(r["ipc"]) * float(r["cycles"]), int(r["roi_insts"]))
        assert int(r["online_ticks"]) == int(r["period"]) * float(r["cycles"])
        if r["arm"] not in CONTROLS:
            assert number(r, "learned_macs") == sum(
                number(r, "learned_mac_" + u) for u in ("indicator", "a", "b")
            )
            assert number(r, "issued_btu") == sum(
                number(r, "learned_" + u + "_sent") for u in ("local", "roots", "children")
            )
            assert (
                number(r, "learned_both") + number(r, "learned_b_only")
                == number(r, "learned_root_plans") + number(r, "learned_bad_root")
                or number(r, "jobs_full") + number(r, "expired") > 0
            )
            assert number(r, "learned_max_mac_queue") <= 8
    return {k: v[0] for k, v in keys.items()}


def baseline(phase, records):
    # An independently rebuilt instrumented Fast and the frozen control must agree.
    checks = []
    old = rows("audit.csv") if phase == "full" else rows("../online/runs.csv")
    ref = {(x["arm"], x["window"]): x for x in old if x["arm"] in CONTROLS}
    for r in records:
        k = r["arm"], r["window"]
        if k not in ref:
            continue
        t = ref[k]
        match = all(
            number(r, key) == number(t, key)
            for key in (
                "online_ticks",
                "dram_bytes",
                "roi_insts",
                "issued_btu",
                "issued_stride",
                "issued_spp",
            )
        )
        checks.append(
            {
                "phase": phase,
                "arm": k[0],
                "window": k[1],
                "ticks": r["online_ticks"],
                "reference": t["online_ticks"],
                "traffic": r["dram_bytes"],
                "match": match,
            }
        )
        if not match:
            raise ValueError((k, r["run"], t["run"]))
    assert len(checks) == (8 if phase == "full" else 24)
    return checks


def reduce(phase, records, index):
    out = []
    for (arm, seed), values in group(records, "arm", "seed").items():
        for scope in ["all", "no_pr", "no_bfs_cc"]:

            def include(x, scope=scope):
                return not (
                    (scope == "no_pr" and x["window"].startswith("gap_pr_"))
                    or (scope == "no_bfs_cc" and x["window"].split("_")[1] in ("bfs", "cc"))
                )

            data = [r for r in values if include(r)]
            row = {
                "phase": phase,
                "arm": arm,
                "seed": seed,
                "scope": scope,
                "n": len(data),
                "ipc": geo(number(x, "ipc") for x in data),
                "dram_ki": geo(number(x, "dram_bytes_per_ki") for x in data),
            }
            for base in [*CONTROLS, "joint"]:
                if base == "joint" and seed == "0":
                    continue
                refs = [index[base, seed if base == "joint" else "0", r["window"]] for r in data]
                row["ipc_vs_" + base] = change(data, refs, "ipc")
                row["traffic_vs_" + base] = change(data, refs, "dram_bytes_per_ki")
                row["wins_vs_" + base] = sum(
                    number(a, "ipc") > number(b, "ipc") for a, b in zip(data, refs, strict=True)
                )
            for key in (
                "l1d_mshr_blocked_cycles_per_ki",
                "l2_mshr_blocked_cycles_per_ki",
                "l3_mshr_blocked_cycles_per_ki",
                "controller_avg_read_queue",
                "controller_avg_write_queue",
                "l2_demand_misses_per_ki",
                "dtb_rdMisses",
            ):
                if all(x[key] for x in data):
                    row[key] = mean(number(x, key) for x in data)

            def total(key, data=data):
                return sum(number(x, key) for x in data)

            def per(k, denom, scale=1):
                return total(k) * scale / max(1, total(denom))

            row.update(
                cycles=total("cycles"),
                requests=total("issued_btu"),
                l2_mshr_mean=per("in_service_l2_sum", "pressure_samples"),
                l2_full_pct=per("full_l2_samples", "pressure_samples", 100),
                l3_full_pct=per("full_l3_samples", "pressure_samples", 100),
                btu_queue_mean=per("btu_q_sum", "pressure_samples"),
                btu_queue_max=max(number(x, "max_queue") for x in data),
                used_pct=per("used_btu", "issued_btu", 100),
                late_pct=per("late_btu", "issued_btu", 100),
                use_mac_pct=per("learned_macs", "cycles", 100 / 32),
                busy_pct=per("learned_busy", "cycles", 100),
                mac_per_load=per("learned_macs", "learned_loads"),
            )
            for k in [
                "xlat_hits",
                "xlat_misses",
                "xlat_faults",
                "xlat_rejected",
                "xlat_busy",
                "budget_denied_polls",
                "jobs_full",
                "issue_full",
                "expired",
                "used_btu",
                "late_btu",
                "unused_btu",
                "issued_stride",
                "issued_spp",
                "pressure_samples",
                "controller_read_retries",
            ]:
                row[k] = total(k)
            for k in [
                "loads",
                "macs",
                "mac_a",
                "mac_b",
                "mac_indicator",
                "mac_wait",
                "mac_drops",
                "decision_drops",
                "history_drops",
                "feedback_overflow",
                "feedback_conflicts",
                "attention_jobs",
                "chosen",
                "null",
                "key_bypass",
                "link_drops",
                "link_full",
                "edges",
                "evaluated",
                "reused",
                "indicator_drops",
                "near",
                "far",
                "none",
                "decision_cycles",
                "neither",
                "a_only",
                "b_only",
                "both",
                "a_evaluated",
                "abstain",
                "a_drops",
                "multi",
                "local_plans",
                "root_plans",
                "scaled_plans",
                "bitmap_plans",
                "direct_plans",
                "two_link_plans",
                "local_sent",
                "roots_sent",
                "children_sent",
                "use_local",
                "use_root",
                "use_child",
            ]:
                row[k] = total("learned_" + k)
            nd = sum(row[k] for k in ("neither", "a_only", "b_only", "both"))
            row["routed_pct"] = 100 * (nd - row["neither"]) / max(1, nd)
            row["cache_pct"] = 100 * row["reused"] / max(1, nd)
            row["decision_delay"] = row["decision_cycles"] / max(1, nd)
            out.append(row)
    return out


def means(records, keys, measures):
    for k, lines in group(records, *keys).items():
        summary = dict(zip(keys, k, strict=True), seeds=len(lines))
        for m in measures:
            values = [float(x[m]) for x in lines if x.get(m, "") != ""]
            if values:
                summary[m], summary[m + "_sd"] = mean_sd(values)
        yield summary


def per_window(phase, records, index):
    for r in records:
        w = r["window"]
        out = {"phase": phase, "arm": r["arm"], "seed": r["seed"], "window": w}
        for name in [*CONTROLS, "joint"]:
            if name == "joint" and r["seed"] == "0":
                continue
            ref = index[name, r["seed"] if name == "joint" else "0", w]
            out["ipc_vs_" + name] = ratio(float(r["ipc"]), float(ref["ipc"]))
            out["traffic_vs_" + name] = ratio(
                float(r["dram_bytes_per_ki"]), float(ref["dram_bytes_per_ki"])
            )
        for name in [
            "ipc",
            "dram_bytes_per_ki",
            "issued_btu",
            "used_btu",
            "late_btu",
            "xlat_misses",
        ]:
            out[name] = number(r, name)
        for name in [
            "edges",
            "root_plans",
            "local_plans",
            "roots_sent",
            "children_sent",
            "local_sent",
            "both",
            "use_child",
            "use_root",
            "use_local",
            "macs",
        ]:
            out[name] = number(r, "learned_" + name)
        yield out


def timely_totals():
    measures = [
        "gained",
        "lost",
        "net",
        "original_misses",
        "reference_timely",
        "timely",
        "late",
        "miss",
        "other",
        "reference_residual",
        "gained_from_residual",
        "gained_from_other",
        "residual_now",
        "residual_new",
        "residual_persistent",
        "all_gained",
        "all_lost",
        "all_net",
    ]
    tables = []
    for (arm, seed), batch in group(rows("coverage.csv"), "arm", "seed").items():
        if arm == "fast":
            continue
        assert len(batch) == 8
        for scope in ["all", "no_pr"]:
            records = [r for r in batch if scope == "all" or not r["window"].startswith("gap_pr_")]
            sums = {k: sum(int(r[k]) for r in records) for k in measures}
            assert (
                sums["gained"] - sums["lost"]
                == sums["net"]
                == sums["timely"] - sums["reference_timely"]
            )
            tables.append(
                dict(
                    arm=arm,
                    seed=seed,
                    scope=scope,
                    **sums,
                    point_change=100 * sums["net"] / sums["original_misses"],
                    recovery_pct=100 * sums["gained_from_residual"] / sums["reference_residual"],
                )
            )
    write(ROOT / "timely_seeds.csv", tables)
    write(
        ROOT / "timely_summary.csv",
        list(means(tables, ("arm", "scope"), measures + ["point_change", "recovery_pct"])),
    )


def omit_window(records, index):
    """Test how sensitive the paired diagnostic results are to one measured window."""
    output = []
    for (arm, seed), data in group(records, "arm", "seed").items():
        if arm == "joint" or arm in CONTROLS:
            continue
        for w in sorted(r["window"] for r in data):
            keep = [r for r in data if r["window"] != w]
            ref = [index["joint", seed, r["window"]] for r in keep]
            output.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "removed": w,
                    "ipc_vs_joint": change(keep, ref, "ipc"),
                    "traffic_vs_joint": change(keep, ref, "dram_bytes_per_ki"),
                }
            )
    write(
        ROOT / "sensitivity.csv",
        list(means(output, ("arm", "removed"), ["ipc_vs_joint", "traffic_vs_joint"])),
    )


def residual_sites():
    """Match the hottest live PC to D32 outcomes and the Fast trace's leading expression."""
    reported = rows("coverage_pc.csv")
    live = [r for r in reported if r["arm"] == "joint" and r["residual_now_rank"] == "1"]
    windows_by_pc = group(rows("overlap_pc.csv"), "window", "pc")
    trace = group(rows("fanout/site.csv"), "window", "consumer_pc")
    totals = group([r for r in rows("coverage.csv") if r["arm"] == "joint"], "window")
    result = []
    for (w,), sites in sorted(group(live, "window").items()):
        assert sorted(int(r["seed"]) for r in sites) == list(SEEDS)
        # Require agreement among all seeds, not a ranking on a truncated union.
        (pc,) = {r["pc"] for r in sites}
        (matched,) = windows_by_pc[w, pc]
        top = min(trace[w, pc], key=lambda r: int(r["rank"]))
        rec = {"window": w, "pc": pc, "seeds": len(sites)}
        for k in ("producer_pc", "shift", "base", "share_of_residual_stall", "rank"):
            rec["fast_" + k] = top[k]
        for k in ("reference_residual", "residual_now", "late", "miss", "gained", "lost", "net"):
            rec[k], rec[k + "_sd"] = mean_sd([int(r[k]) for r in sites])
        assert isclose(rec["residual_now"], float(matched["joint_residual"]))
        assert isclose(rec["late"] + rec["miss"], rec["residual_now"])
        for k in (
            "d32_residual",
            "d32_rescues",
            "d32_rescue_share",
            "joint_rescues",
            "joint_rescue_share",
            "both_residual",
        ):
            rec[k] = matched[k]
        count = len(sites)
        assert count == len(totals[w,])
        rec["window_residual"] = sum(int(r["residual_now"]) for r in totals[w,]) / count
        rec["share_of_window"] = rec["residual_now"] / rec["window_residual"]
        rec["late_share"] = rec["late"] / rec["residual_now"]
        result.append(rec)
    assert len(result) == len(totals) == len(windows())
    write(ROOT / "residual_sites.csv", result)


def main():
    timely_totals()
    residual_sites()
    seeds = []
    checks = []
    workloads = []
    runs = []
    for phase in ["full", "short"]:
        data = rows(phase + ".csv")
        if phase == "full":
            data = [x for x in data if x["arm"] != "fast"] + rows("control.csv")
        ix = validate(data, phase)
        if phase == "full":
            omit_window(data, ix)
        checks.extend(baseline(phase, data))
        seeds.extend(reduce(phase, data, ix))
        workloads.extend(per_window(phase, data, ix))
        runs.extend(data)
    write(ROOT / "checks.csv", checks)
    write(ROOT / "seeds.csv", seeds)
    keys = ("phase", "arm", "scope")
    metrics = sorted(set().union(*(r.keys() for r in seeds)) - set(keys) - {"seed", "n"})
    write(ROOT / "summary.csv", list(means(seeds, keys, metrics)))
    write(
        ROOT / "windows.csv",
        list(
            means(
                workloads,
                ("phase", "arm", "window"),
                sorted(
                    set().union(*(r.keys() for r in workloads)) - {"phase", "arm", "seed", "window"}
                ),
            )
        ),
    )
    evidence = []
    additional = ROOT / "bc_authorize.csv"
    extra = rows(additional.name)
    assert len(extra) == 5 and {int(r["seed"]) for r in extra} == set(SEEDS)
    runs.extend(extra)
    for x in runs + rows("screen.csv") + rows("steady.csv") + rows("tune.csv") + rows("audit.csv"):
        d = STUDY / x["run"]
        manifest = (d / "complete.json").read_bytes()
        job = json.loads(manifest)
        digest = hashlib.sha256(manifest).hexdigest()
        assert digest[:16] == d.name
        assert job["measure"] == int(x["roi_insts"])
        assert job["arm"] == x["arm"]
        evidence.append(
            {
                "run": x["run"],
                "seed": x["seed"],
                "manifest": digest,
                "stats": hashlib.sha256((d / "m5out/stats.txt").read_bytes()).hexdigest(),
                "counters": hashlib.sha256((d / "m5out/m9.json").read_bytes()).hexdigest(),
            }
        )
    assert len({x["run"] for x in evidence}) == len(evidence)
    write(ROOT / "runs.csv", evidence)
    print("Verified", len(evidence), "distinct simulations and", len(checks), "control pairs.")


if __name__ == "__main__":
    main()
