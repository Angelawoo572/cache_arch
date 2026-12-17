"""Summarize the preselected system across later windows without retuning any model."""

import argparse
from math import isclose
from pathlib import Path

from brain_results import means
from list_results import exact
from route_adaptive import global_order
from route_lead import baseline
from route_lead import name as lead_name
from route_results import paired_wait, scopes
from route_trials import BASE, OUT, SEEDS, load, read, windows, write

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


def refresh_early():
    """Recompute Fast ratios on the original runs without changing the selected policies."""
    import route_adaptive
    import route_lead
    import route_position

    refs = route_lead.early_reference()
    for stage, module in (
        ("lead", route_lead),
        ("advance", route_lead),
        ("position", route_position),
        ("adaptive", route_adaptive),
        ("capacity", None),
    ):
        phase = stage + "_early"
        rows = table(phase)
        for row in rows:
            row["fast_ipc"] = refs[row["window"]]
            row["ipc_ratio"] = float(row["ipc"]) / row["fast_ipc"]
        write(OUT / (phase + ".csv"), rows)
        if module:
            route_lead.ordered(rows, refs, phase, module.choices(phase))
    write(OUT / "combined_early_ranking.csv", global_order())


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
        ref = stats[w, "fast"]
        check_cohort(r, ref)
        row.update(
            ipc_fast=ref["ipc"],
            pct_vs_fast=r["ipc_vs_fast"],
            sd_vs_fast=r["ipc_vs_fast_sd"],
            seed_wins_vs_fast=r["positive_seeds_vs_fast"],
            paired_wins_vs_fast=r["paired_wins_vs_fast"],
            cycles_vs_fast=r["cycles_vs_fast"],
            wait_vs_fast=r["wait_vs_fast"],
            dram_pct_vs_fast=r["dram_vs_fast"],
            ipc=r["ipc"],
        )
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
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-early", action="store_true")
    if parser.parse_args().refresh_early:
        refresh_early()
        return
    rows = list(audit(PHASES))
    write(OUT / "run_ledger.csv", rows)
    matches = list(fixed_comparison())
    if matches:
        write(OUT / "fixed_check.csv", matches)
    arm = load("adaptive.json")["overall"]
    assert arm in {r["arm"] for r in global_order()}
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
    write(OUT / "scorecard.csv", report)
    print(
        rows[-1],
        arm,
        {"fast": sum(float(r["pct_vs_fast"]) > 0 for r in report[:-1])},
    )


if __name__ == "__main__":
    main()
