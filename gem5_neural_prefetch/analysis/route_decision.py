"""Summarize the preselected system across later windows without retuning any model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isclose
from pathlib import Path

from brain_results import group, means
from list_results import exact
from route_adaptive import global_order
from route_lead import baseline
from route_lead import name as lead_name
from route_results import paired_wait, scopes
from route_trials import BASE, OUT, SEEDS, load, read, windows, write
from route_wait import window

PHASES = [
    "probe",
    "bank",
    "gate",
    "child",
    "control",
    "watch",
    "edges",
    "held",
    "transfer",
    "paired",
    "attention_early",
    "attention",
    "joint_probe",
    "lead_early",
    "lead",
    "advance_early",
    "advance",
    "position_early",
    "position",
    "adaptive_early",
    "adaptive",
    "capacity_early",
    "capacity",
]


def table(name):
    return read(OUT / (name + ".csv"))


def audit(phases):
    manifests = set()
    paths = set()
    for p in phases:
        rows = exact(table(p))
        checks = exact(table(p + "_audit"))
        assert rows.keys() == checks.keys()
        for key, r in rows.items():
            c = checks[key]
            assert Path(r["run"]).name == c["manifest"][:16]
            assert r["run"] not in paths
            paths.add(r["run"])
            manifests.add(c["manifest"])
            assert int(r["warmup"]) == BASE["warmup"]
            assert int(r["roi_insts"]) == BASE["measure"]
            assert isclose(float(r["cycles"]) * float(r["ipc"]), BASE["measure"])
        builds = {Path(c["executable"]).name for c in checks.values()}
        assert len(builds) == 1
        yield {
            "phase": p,
            "executable": builds.pop(),
            "runs": len(rows),
            "windows": len({r["window"] for r in rows.values()}),
            "measured": len(rows) * BASE["measure"],
            "retired_loads": sum(int(r["load_commits"]) for r in rows.values()),
            "unique_manifests_to_date": len(manifests),
            "distinct_run_paths_to_date": len(paths),
        }


def fixed_comparison():
    # The reference lead and the early constant can occupy the same log
    # bucket. In that case, the two paths should yield identical executions.
    ref, spacing = baseline()
    fixed = int(load("fields/choice.json")["fixed"])
    arm = lead_name(fixed, spacing)
    if arm not in load("lead.json")["arms"]:
        return

    def lg(d):
        return (32 * ((d + 1).bit_length() - 1) + 6) // 12

    for suffix in ("_early", ""):
        a, b = [exact(table(p + suffix)) for p in ("lead", "position")]
        u, v = [exact(table(p + suffix + "_audit")) for p in ("lead", "position")]
        for (other, s, w), row in b.items():
            if other != "pos_fixed":
                continue
            k = (arm, s, w)
            refrow = a[k]
            matches = {
                key: int(refrow[key] == row[key])
                for key in (
                    "online_ticks",
                    "dram_bytes",
                    "issued_btu",
                    "late_btu",
                    "used_btu",
                    "load_wait_ticks",
                )
            }
            matches["wait_hash"] = int(u[k]["wait_sha256"] == v[other, s, w]["wait_sha256"])
            yield dict(
                phase=suffix.lstrip("_") or "later",
                arm=arm,
                seed=s,
                window=w,
                original_bucket=lg(ref),
                constant_bucket=lg(fixed),
                **matches,
            )


def cohorts(data, cov, arm, prefix):
    # A cohort depends on both executions. Recompute it for each seed.
    ledger = []
    for s in SEEDS:
        items = [data[arm, str(s), w] for w in windows()]
        for scope, part in scopes(items):
            rows = list(paired_wait({"scope": scope, "seed": s, "arm": arm}, part, cov))
            assert sum(r["loads"] for r in rows) == sum(int(r["load_commits"]) for r in part)
            ledger.extend(rows)
    keys = ["arm", "scope", "cohort"]
    write(OUT / (prefix + "_wait_by_seed.csv"), ledger)
    write(OUT / (prefix + "_wait.csv"), list(means(ledger, keys, list(ledger[0])[4:])))


def outcome(data, cov, arm, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        events = [r for part in pool.map(partial(window, data, cov, arm), windows()) for r in part]
    fields = ["loads", "d32_cycles", "ml_cycles", "difference"]
    for (s, d, a), rows in group(events, "seed", "d32", "ml").items():
        events.append(
            dict(scope="all", seed=s, d32=d, ml=a, **{k: sum(r[k] for r in rows) for k in fields})
        )
    write(OUT / "selected_outcomes_by_seed.csv", events)
    write(OUT / "selected_outcomes.csv", list(means(events, ["scope", "d32", "ml"], fields)))


SHARED = ("load_commits", "original_misses", "reference_residual")


def check_cohort(row, ref):
    # "loads" counts entries seen by the learned path only.
    for field in SHARED:
        assert float(row[field]) == float(ref[field]), (row["scope"], ref["arm"], field)


def scorecard(arm):
    stats = {
        (r["scope"], r["arm"]): r
        for kind in ("windows", "summary")
        for r in table("adaptive_" + kind)
    }
    for w in [*windows(), "all"]:
        r = stats[w, arm]
        row = {"window": w, "arm": arm}
        for base in ("fast", "conventional"):
            ref = stats[w, base]
            check_cohort(r, ref)
            label = "d32" if base == "conventional" else "fast"
            row["ipc_" + label] = ref["ipc"]
            row["pct_vs_" + label] = r["ipc_vs_" + base]
            row["sd_vs_" + label] = r["ipc_vs_" + base + "_sd"]
            row["seed_wins_vs_" + label] = r["positive_seeds_vs_" + base]
            row["paired_wins_vs_" + label] = r["paired_wins_vs_" + base]
            row["cycles_vs_" + label] = r["cycles_vs_" + base]
            row["wait_vs_" + label] = r["wait_vs_" + base]
            row["dram_pct_vs_" + label] = r["dram_vs_" + base]
        row["ipc"] = r["ipc"]
        for field in SHARED:
            row[field] = r[field]
        for name in (
            "accuracy",
            "timeliness",
            "gap_coverage",
            "coverage",
            "gained",
            "lost",
            "net",
            "issued_btu",
            "mlp",
            "l2_mshr_blocked_cycles_per_ki",
            "controller_avg_read_queue",
            "issuer_mean",
            "issue_full",
            "xlat_hits",
            "xlat_misses",
            "xlat_rejected",
        ):
            row[name] = r[name]
            row["d32_" + name] = stats[w, "conventional"][name]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    rows = list(audit(PHASES))
    write(OUT / "run_ledger.csv", rows)
    matches = list(fixed_comparison())
    if matches:
        write(OUT / "fixed_check.csv", matches)
    arm = load("adaptive.json")["overall"]
    assert arm == global_order()[0]["arm"]
    summary = next(r for r in table("adaptive_summary") if r["scope"] == "all" and r["arm"] == arm)
    phase = summary["phase"]
    data = exact(table("control") + table(phase))
    cov = exact(table("control_coverage") + table(phase + "_coverage"))
    report = list(scorecard(arm))
    cohorts(data, cov, arm, "selected")
    cohorts(
        exact(table("advance")),
        exact(table("advance_coverage")),
        load("advance.json")["overall"],
        "completion",
    )
    outcome(data, cov, arm, args.jobs)
    write(OUT / "scorecard.csv", report)
    print(
        rows[-1],
        arm,
        {b: sum(float(r["pct_vs_" + b]) > 0 for r in report[:-1]) for b in ("fast", "d32")},
    )


if __name__ == "__main__":
    main()
