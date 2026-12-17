"""Audit the B launch experiments and compare equal-work runs within each fit.

Link counters describe visits to the launch meter. A busy job can return many
times. A launch precedes translation and does not imply a packet was sent.
The ROI inherits warm-up jobs and can end with outstanding work.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from statistics import geometric_mean, mean

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import group, means, number
from group_audit import check_by_window, verify
from group_results import compare, totals
from group_trials import OUT as GROUPS
from group_trials import PREVIOUS, SEEDS, STUDY, load, read, windows, write
from list_results import FLOW, PRESSURE, exact, key
from route_audit import digest
from route_coverage import breakdown
from route_results import COVER, INTERVALS, ROUTING, ratio
from schedule_trials import OUT, after, arms, keys

SOURCES = ("root", "child", "local", "other")
STAGES = [
    "observe",
    "feedback",
    "root",
    "tap",
    "link",
    "translate",
    "probe",
    "read",
    "wait",
    "authorize",
]
PORTS = ["transform", "translate", "probe", "read", "other"]
LINK = [
    "first",
    "retry",
    "busy",
    "busy_first",
    "denied",
    "launch",
    "launch_retry",
    "wait_cycles",
    "expired_first",
    "expired_launch",
    "expired_retry",
    "at_deadline",
    "retry_full",
]
COUNTERS = (
    ["jobs_full", "issue_full"]
    + ["jobs_full_" + k for k in STAGES]
    + ["link_" + k for k in LINK]
    + ["busy_expired_" + k for k in PORTS]
)
CONTROLS = ("fixed", "fast", "conventional", "open_root", "open", "attention2", "geometric")


def check_schedule(row):
    """Conserve each source separately, including failed retry enqueues."""
    total = {k: 0 for k in COUNTERS}
    for src in SOURCES:
        s = {k: int(row[f"learned_sched_{src}_{k}"]) for k in COUNTERS}
        assert min(s.values()) >= 0
        assert s["jobs_full"] == sum(s["jobs_full_" + k] for k in STAGES)
        assert s["link_retry_full"] <= min(s["jobs_full_link"], s["link_busy"])
        first, retry = s["link_first"], s["link_retry"]
        busy, launch = s["link_busy"], s["link_launch"]
        assert first + retry == busy + launch + s["link_denied"]
        assert s["link_busy_first"] <= min(first, busy)
        assert s["link_launch_retry"] <= min(retry, launch, s["link_wait_cycles"])
        fresh_launch = launch - s["link_launch_retry"]
        assert 0 <= first - s["link_busy_first"] - fresh_launch <= s["link_denied"]
        assert s["link_expired_first"] <= first
        assert s["link_expired_launch"] + s["link_at_deadline"] <= launch
        assert s["link_expired_retry"] <= s["link_launch_retry"]
        assert (
            0
            <= s["link_expired_launch"] - s["link_expired_retry"]
            <= min(fresh_launch, s["link_expired_first"])
        )
        for k, v in s.items():
            total[k] += v
    for k in ("jobs_full", "issue_full"):
        assert total[k] == int(row[k]), (k, total[k], row[k])
    assert sum(total["busy_expired_" + k] for k in PORTS) <= int(row["expired"])
    return total


def launch_metrics(counts):
    """Use pooled counts for ratios. A job already busy at ROI start may launch here."""
    first, launched = counts["link_first"], counts["link_launch"]
    visits = first + counts["link_retry"]
    return {
        "link_visits": visits,
        "link_busy_pct": ratio(counts["link_busy"], visits, 100),
        "link_busy_first_pct": ratio(counts["link_busy_first"], first, 100),
        "link_wait_per_launch": ratio(counts["link_wait_cycles"], launched),
        "link_wait_per_retry_launch": ratio(
            counts["link_wait_cycles"], counts["link_launch_retry"]
        ),
        "link_past_or_at_deadline": counts["link_expired_launch"] + counts["link_at_deadline"],
    }


@lru_cache(None)
def previous(early):
    phase = "advance_early" if early else "advance"
    fixed = load("advance.json")["overall"]
    data = exact(read(PREVIOUS / (phase + ".csv")))
    stamps = exact(read(PREVIOUS / (phase + "_audit.csv")))
    return {(s, w): {**r, **stamps[a, s, w]} for (a, s, w), r in data.items() if a == fixed}


def descriptor(job):
    args = job["args"]
    path = Path(args[args.index("--neural-config") + 1])
    assert digest(path.read_bytes()) == job["sha256"][str(path)]
    return path.read_text().split()


def settings(tokens, parent):
    """Neither the scaled lead nor the stream controls may alter a gate feature."""
    start = tokens.index("schedule1")
    base = tokens[:start]
    assert parent[-1] == "return1" and len(base) == len(parent)
    assert base[:1] == parent[:1] and base[4:11] == parent[4:11] and base[12:] == parent[12:]
    assert base[1:3] == parent[1:3] and int(base[9]) == 0
    spacing = int(base[11])
    distance, order, slack = map(int, tokens[start + 1 : start + 4])
    assert 0 < distance <= 128 and 0 <= order <= 4 and 0 <= slack <= 4
    assert spacing > 0
    extra = tokens[start + 4 :]
    prefilter = unmetered = overlap = period = 0
    if extra[:1] == ["stream1"]:
        prefilter, unmetered, overlap = map(int, extra[1:4])
        extra = extra[4:]
        assert prefilter in (0, 1, 2) and unmetered in (0, 1) and overlap in (0, 1)
        assert not unmetered or spacing == 1
        assert not overlap or order
    if extra:
        assert len(extra) == 3 and extra[0] == "pressure1"
        period = int(extra[1])
        assert period in (1, 4, 16) and slack == 0
    return {
        "scaled_steps": distance,
        "launch_spacing": 0 if unmetered else spacing,
        "order_mode": order,
        "slack_quarters": slack,
        "prefilter_mode": prefilter,
        "remove_pre_meter": unmetered,
        "overlap_mux": overlap,
        "pressure_period": period,
    }


@lru_cache(None)
def choices(phase):
    return arms(phase)


def check_config(row, prior, phase):
    path = STUDY / row["run"]
    job = json.loads((path / "complete.json").read_bytes())
    raw = (STUDY / prior["run"] / "complete.json").read_bytes()
    assert digest(raw) == prior["manifest"]
    old = json.loads(raw)
    assert row["placement"] == "L2"
    for k in ("window", "warmup", "measure", "mode"):
        assert job[k] == old[k]
    for k in ("--binary", "--args", "--checkpoint", "--ml-dest"):
        assert job["args"][job["args"].index(k) + 1] == old["args"][old["args"].index(k) + 1]

    # Simulator builds can differ. The workload, graph and checkpoint must agree.
    def inputs(j):
        return {p: v for p, v in j["inputs"].items() if p != j["gem5"]}

    assert inputs(job) == inputs(old)
    tokens, parent = descriptor(job), descriptor(old)
    config = settings(tokens, parent)
    for idx in (1, 2, tokens.index("route1") + 5):
        model = str(STUDY / tokens[idx])
        assert job["sha256"][model] == old["sha256"][model]
    # Only the B cutoff can be opened. Validate every packed weight, the A
    # cutoff, model timing and grant lifetime against the frozen parent.
    root = (STUDY / tokens[3]).read_text().splitlines()
    original = (STUDY / parent[3]).read_bytes()
    assert digest(original) == old["sha256"][str(STUDY / parent[3])]
    before = original.decode().splitlines()
    assert root[:1] == before[:1] and root[2:] == before[2:]
    costs, expected = root[1].split(), before[1].split()
    assert costs[:5] == expected[:5] and costs[6:] == expected[6:]
    assert costs[5] == expected[5] or int(costs[5]) == -(2**31)
    config["open_cut"] = int(costs[5] != expected[5])
    local = (STUDY / tokens[tokens.index("route1") + 5]).read_text().split()
    config["root_macs"] = int(costs[0])
    config["local_macs"] = (int(local[1]) + 1) * int(local[2])
    config["parent_manifest"] = prior["manifest"]
    spec = choices(phase)[row["arm"]]
    gate = spec["gate"]
    assert config["open_cut"] == (gate == "grant")
    assert config["scaled_steps"] == spec["steps"]
    assert config["order_mode"] == spec["order"]
    assert config["launch_spacing"] == spec["spacing"]
    assert config["overlap_mux"] == spec["parallel"]
    assert config["prefilter_mode"] == spec["pre"]
    assert config["slack_quarters"] == (int(gate[-1]) if gate.startswith("slack") else 0)
    assert bool(config["pressure_period"]) == (gate in ("full", "blind"))
    config["pressure_cost"] = 0
    if config["pressure_period"]:
        pressure = STUDY / tokens[-1]
        h = pressure.read_text().split()
        assert h[:2] == ["route1", "8"]
        config["pressure_sha256"] = job["sha256"][str(pressure)]
        config["pressure_cost"] = (int(h[1]) + 1) * int(h[2])
        assert config["pressure_period"] == after("pressure")["period"]
        (image,) = [
            r
            for r in read(OUT / "pressure_selected.csv")
            if r["mask"] == gate and int(r["seed"]) == int(row["seed"])
        ]
        assert config["pressure_sha256"] == image["sha256"]
    return config


def check_logic(row, cfg):
    def n(name):
        return int(row.get("learned_" + name) or 0)

    assert n("local_queries") == n("local_scored")
    assert n("local_gate_macs") == cfg["local_macs"] * (n("local_queries") - n("local_gate_busy"))
    assert n("mac_indicator") == (
        cfg["root_macs"] * n("evaluated") + n("local_gate_macs") + n("pressure_macs")
    )
    assert n("pressure_ready") + n("pressure_busy") == n("pressure_queries")
    assert n("pressure_open") <= n("pressure_ready")
    assert n("pressure_macs") == cfg["pressure_cost"] * n("pressure_ready")
    if cfg["pressure_period"]:
        # Warm-up can leave part of a sampling interval in the accumulator.
        interval = cfg["pressure_period"] * 256
        assert abs(n("pressure_queries") * interval - int(row["load_commits"])) < interval
    else:
        assert n("pressure_queries") == 0
    assert n("authorized_links") == n("root_plans") + n("list_plans")
    assert n("return_plans") <= n("return_lookup") and n("return_plans") <= n("root_plans")
    assert n("sched_return_busy_match") <= n("return_busy")
    assert n("sched_prefilter_reject") + n("return_busy") + n("return_lookup") <= n("return_events")
    if cfg["prefilter_mode"] != 2:
        assert not n("sched_prefilter_reject")
    assert n("sched_relax_commit") <= n("pass_b") <= n("linked_scored")
    assert n("sched_relax_return") <= n("return_plans")
    if cfg["open_cut"]:
        assert n("pass_b") == n("linked_scored")
    if not (cfg["slack_quarters"] or cfg["pressure_period"]):
        assert not (n("sched_relax_commit") or n("sched_relax_return"))
    order = cfg["order_mode"]
    pairs = n("sched_pair")
    assert n("sched_reversed") <= pairs
    if order:
        assert pairs >= n("list_plans")
    else:
        assert not pairs
    if order <= 2:
        assert n("sched_reversed") == (pairs if order == 2 else 0)


def same_execution(now, before, fields):
    for k in (
        "online_ticks",
        "load_wait_ticks",
        "dram_bytes",
        "issued_btu",
        "used_btu",
        "late_btu",
    ):
        assert int(now[k]) == int(before[k]), (now["window"], k)
    for k in fields:
        assert now[k] == before[k], (now["window"], k)


def coverage(row):
    w, n = row["window"], int(row["load_commits"])
    ref = source(w, n)
    fast = np.fromfile(DATA / (w + ".u8"), "u1")
    original = (fast & 32) != 0
    assert len(fast) == n and np.array_equal(original, (ref[:, 9] & 32) != 0)
    outcome = live(row, ref)
    assert digest(outcome) == row["outcome_sha256"]
    if row["arm"] == "fast":
        assert np.array_equal(fast & 3, outcome)
    return breakdown(fast & 3, outcome, original)


def audit(row, phase):
    arm, seed, w = key(row)
    prior = previous(w.endswith("__o0"))[seed, w]
    assert row["period"] == prior["period"] and row["load_commits"] == prior["load_commits"]
    cfg = check_config(row, prior, phase)
    check_logic(row, cfg)
    meter = check_schedule(row)
    if cfg["remove_pre_meter"]:
        assert meter["link_busy"] == 0
    stamp = verify(row, reproduce=False)
    if choices(phase)[arm] == choices("pairs")["parent"]:
        same_execution({**row, **stamp}, prior, ("wait_sha256",))
    measures = coverage({**row, **stamp})
    print("checked", arm, seed, w, flush=True)
    return {**stamp, **cfg, **measures, **meter, **launch_metrics(meter)}


EXTRA = [
    "return_events",
    "return_lookup",
    "return_busy",
    "return_disagree",
    "return_skip",
    "pressure_queries",
    "pressure_busy",
    "pressure_ready",
    "pressure_open",
    "pressure_macs",
    "sched_pair",
    "sched_reversed",
    "sched_relax_commit",
    "sched_relax_return",
    "sched_return_busy_match",
    "sched_prefilter_reject",
]
TRAFFIC = [
    "trigger_drops",
    "probe_busy",
    "xlat_busy",
    "xlat_faults",
    "probes",
    "read_attempts",
    "reads",
    "retries",
    "expired",
    "present",
    "inflight",
    "duplicates",
    "pressure_samples",
    "btu_q_sum",
    "full_l1d_samples",
    "full_l2_samples",
    "full_l3_samples",
    "in_service_l1d_sum",
    "in_service_l2_sum",
    "in_service_l3_sum",
    "budget_denied_polls",
    "dram_bytes",
    "dram_read_bytes",
    "dram_write_bytes",
    "rob_orphan",
    "rob_commit_cycles",
]


def score(rows):
    """Use sums for event counts and equal-weight windows for IPC ratios."""

    def total(k):
        return sum(number(r, k) for r in rows)

    out = totals(rows)
    for k in (
        "scaled_steps",
        "launch_spacing",
        "order_mode",
        "slack_quarters",
        "open_cut",
        "prefilter_mode",
        "remove_pre_meter",
        "overlap_mux",
        "pressure_period",
        "pressure_cost",
    ):
        (out[k],) = {int(r[k]) for r in rows}
    out["windows"] = len(rows)
    out["ipc"] = geometric_mean(float(r["ipc"]) for r in rows)
    out["dram_ki"] = geometric_mean(float(r["dram_bytes_per_ki"]) for r in rows)
    out.update({k: total(k) for k in TRAFFIC})
    out.update({k: total("learned_" + k) for k in FLOW + ROUTING + EXTRA})
    out.update({k: mean(number(r, k) for r in rows) for k in PRESSURE})
    for k in ("max_jobs", "max_queue", "in_service_l2_max", "in_service_l3_max"):
        out[k] = max(number(r, k) for r in rows)
    for level in ("l1d", "l2", "l3"):
        out[level + "_in_service"] = ratio(
            out["in_service_" + level + "_sum"], out["pressure_samples"]
        )
        out[level + "_full_pct"] = ratio(
            out["full_" + level + "_samples"], out["pressure_samples"], 100
        )
    out["btu_occupancy"] = ratio(out["btu_q_sum"], out["pressure_samples"])
    out["xlat_hit_pct"] = ratio(out["xlat_hits"], out["xlat_hits"] + out["xlat_misses"], 100)
    out["pressure_open_pct"] = ratio(out["pressure_open"], out["pressure_ready"], 100)
    out["return_busy_match_pct"] = ratio(out["sched_return_busy_match"], out["return_busy"], 100)
    out["reversal_pct"] = ratio(out["sched_reversed"], out["sched_pair"], 100)
    (period,) = {int(r["period"]) for r in rows}
    out.update({k + "_cycles": total(k + "_ticks") / period for k in INTERVALS})
    out["mlp"] = ratio(out["l2_miss_service_cycles"], out["l2_miss_busy_cycles"])
    used, late = (
        sum(total(k + "_" + p) for p in ("btu", "stride", "spp")) for k in ("used", "late")
    )
    out["all_timeliness"] = ratio(used, used + late, 100)
    out.update({k: total(k) for k in [*COVER, "reference_timely"]})
    out["coverage"] = ratio(out["timely"], out["original_misses"], 100)
    out["gap_recovery"] = ratio(out["gained_from_residual"], out["reference_residual"], 100)
    for prefix in ("", *("sched_" + s + "_" for s in SOURCES)):
        # Empty prefix uses the pooled counts saved by audit().
        counts = {k: total(("learned_" if prefix else "") + prefix + k) for k in COUNTERS}
        out.update({prefix + k: v for k, v in {**counts, **launch_metrics(counts)}.items()})
    return out


def controls():
    data = {}
    for phase in ("head", "gates", "selectors"):
        records = exact(read(GROUPS / (phase + ".csv")))
        stamps = exact(read(GROUPS / (phase + "_audit.csv")))
        assert set(stamps) == set(records)
        for k, r in records.items():
            if k[0] in CONTROLS:
                assert r["run"].endswith(stamps[k]["manifest"][:16])
                data[k] = {**r, **stamps[k]}
    return data


def summarize(index, base):
    for w in windows():
        now = index["parent", str(SEEDS[0]), w]
        before = base["fixed", str(SEEDS[0]), w]
        same_execution(
            now,
            before,
            ("wait_sha256", "rob_sha256", "demand_sha256", "fills_sha256", "outcome_sha256"),
        )

    paired = []
    for (arm, seed), entries in group(index.values(), "arm", "seed").items():
        assert {r["window"] for r in entries} == set(windows())
        for scope in ("all", *windows(), "no_pr", "no_bc", "no_bfs_cc"):
            runs = [
                r
                for r in entries
                if scope in ("all", r["window"])
                or (
                    scope.startswith("no_")
                    and r["window"].split("_")[1] not in scope.split("_")[1:]
                )
            ]
            result = dict(arm=arm, seed=seed, scope=scope, **score(runs))
            for name in CONTROLS:
                s = "0" if name in ("fast", "conventional") else seed
                ref = [base[name, s, r["window"]] for r in runs]
                diff = compare(runs, ref)
                props = totals(ref)
                for k in (
                    "all_accuracy",
                    "accuracy",
                    "timeliness",
                    "issued_btu",
                    "head",
                    "rob_zero",
                ):
                    diff[k] = result[k] - props[k] if result[k] != "" and props[k] != "" else ""
                assert sum(int(r["original_misses"]) for r in ref) == result["original_misses"]
                assert (
                    sum(int(r["reference_residual"]) for r in ref) == result["reference_residual"]
                )
                for metric, field, denom in (
                    ("coverage", "timely", "original_misses"),
                    ("gap_recovery", "gained_from_residual", "reference_residual"),
                ):
                    before = ratio(sum(int(r[field]) for r in ref), result[denom], 100)
                    diff[metric] = result[metric] - before if before != "" else ""
                result.update({k + "_vs_" + name: v for k, v in diff.items()})
            paired.append(result)
    write(OUT / "results_by_seed.csv", paired)
    write(OUT / "results.csv", list(means(paired, ["arm", "scope"], list(paired[0])[3:])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["pairs", "timing", "context", "screen", "refine", "later"])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--summary-only", action="store_true")
    opt = p.parse_args()
    data = read(OUT / (opt.phase + "_runs.csv"))
    idx = exact(data)
    assert set(idx) == {(a, str(s), w) for a, s, w in keys(opt.phase)}
    path = OUT / (opt.phase + "_audit.csv")
    with ProcessPoolExecutor(opt.jobs) as pool:
        if not opt.summary_only:
            checked = check_by_window(pool, partial(audit, phase=opt.phase), data)
            assert len({r["manifest"] for r in checked}) == len(data)
            assert len({r["executable"] for r in checked}) == 1
            write(path, checked)
        stamps = exact(read(path))
        assert set(stamps) == set(idx)
        for k, r in idx.items():
            assert r["run"].endswith(stamps[k]["manifest"][:16])
            r.update(stamps[k])
        if opt.phase == "later":
            base = controls()
            for r, cov in zip(base.values(), pool.map(coverage, base.values()), strict=True):
                r.update(cov)
            summarize(idx, base)


if __name__ == "__main__":
    main()
