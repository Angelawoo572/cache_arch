"""Regenerate summary tables and reconcile run, address and cycle accounting.

Requires only the published CSVs. Use standard Python with no simulator.
"""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/groups"
PHASES = ("head", "isolated", "gates", "selectors")
TALLIES = (
    "committed",
    "original",
    "fast_timely",
    "timely",
    "gained",
    "lost",
    "gap",
    "rescued",
    "late",
    "missed",
    "gap_pending",
    "pending",
    "head",
)
QOS = (
    "ipc_vs_fast",
    "dram_vs_fast",
    "cycles_vs_fast",
    "accuracy",
    "timeliness",
    "all_accuracy",
    "issued_btu",
    "mac_load",
)


def table(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def group(rows, *keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def average(rows, keys):
    for key, items in group(rows, *keys).items():
        row = dict(zip(keys, key, strict=True), seeds=len(items))
        for k in rows[0]:
            if k in keys or k == "seed":
                continue
            values = [float(r[k]) for r in items if r[k] != ""]
            if k in ("accuracy", "timeliness"):
                row[k + "_defined"] = len(values)
                if len(values) != len(items):
                    values = []
            else:
                assert len(values) in (0, len(items))
            row[k] = mean(values) if values else ""
            row[k + "_sd"] = stdev(values) if len(values) >= 2 else (0 if values else "")
        yield row


def ledger():
    seen = set()
    for stage in ("profile", *PHASES):
        raw = table(stage)
        checks = table(stage + "_audit")
        assert len(raw) == len(checks)
        for r, a in zip(raw, checks, strict=True):
            keys = ["arm", "window", "seed"]
            assert all(r[k] == a[k] for k in keys)
            assert a["manifest"] not in seen
            seen.add(a["manifest"])
            yield dict(
                phase=stage,
                **{k: r[k] for k in keys},
                insts=r["roi_insts"],
                cycles=r["cycles"],
                loads=r["load_commits"],
                manifest=a["manifest"],
                executable=a["executable"],
                rechecked=int(bool(a.get("archived_execution"))),
                issue_missing=a.get("issue_missing", ""),
                pa_changed=a.get("pa_changed", ""),
            )


def scores():
    rows = {
        key: r
        for key, (r,) in group(table("controls_seeds"), "arm", "scope", "seed").items()
        if not key[1].startswith("no_")
    }
    for stage in PHASES:
        raw = table(stage + "_groups_by_seed")
        for key, parts in group(raw, "arm", "window", "seed").items():
            assert len(parts) == len({r["group"] for r in parts}) == 5
            src = rows.pop(key)
            counts = {k: sum(int(r[k]) for r in parts) for k in TALLIES}
            assert counts["committed"] == float(src["load_commits"])
            assert counts["head"] == float(src["head"]) and counts["pending"] == float(
                src["rob_pending"]
            )
            counts["net"] = counts["gained"] - counts["lost"]
            assert counts["net"] == counts["timely"] - counts["fast_timely"]
            counts["coverage"] = 100 * counts["timely"] / counts["original"]
            counts["gap_recovery"] = 100 * counts["rescued"] / counts["gap"]
            yield dict(arm=key[0], scope=key[1], seed=key[2], **{k: src[k] for k in QOS}, **counts)
    assert not rows


def matched():
    for r in table("crossing_by_seed"):
        assert int(r["neither"]) + int(r["a_only"]) + int(r["b_only"]) + int(r["shared"]) == int(
            r["gaps"]
        )
        assert sum(
            int(r[k]) for k in ("retained_a", "retained_b", "retained_shared", "combined_only")
        ) == int(r["combined"])
    keys = ("scope", "arm", "seed")
    controls = group(table("controls_seeds"), *keys)
    for r in table("rob_budget_by_seed"):
        (run,) = controls[tuple(r[k] for k in keys)]
        for name in ("cycles", "pending"):
            assert int(r["delta_" + name]) == float(run[name + "_vs_fast"])
    cells = group(table("rob_transitions_by_seed"), *keys)
    chains = group(table("rob_chain_by_seed"), *keys)
    for r in table("rob_cohorts_by_seed"):
        if r["cohort"] != "unresolved":
            continue
        key = tuple(r[k] for k in keys)
        subset = [x for x in cells[key] if x["ml"] != "timely"]
        strict = [x for x in subset if x["ml"] != "other"]
        linked = [x for x in chains[key] if x["cohort"] == "unresolved" and x["downstream"] == "1"]
        assert len(subset) == 6 and len(strict) == 4 and len(linked) == 2
        for name, items in (("unresolved", subset), ("strict", strict), ("downstream", linked)):
            vals = {
                k: sum(float(x[k]) for x in items)
                for k in (
                    "loads",
                    "delta_wait",
                    "delta_head",
                    "delta_pending",
                    "delta_data_pending",
                )
            }
            if name == "unresolved":
                assert all(isclose(v, float(r[k]), abs_tol=1e-6) for k, v in vals.items())
            yield dict(zip(keys, key, strict=True), subset=name, **vals)


def main():
    runs = list(ledger())
    rows = list(scores())
    checks = list(matched())
    write("run_ledger", runs)
    write("scorecard_by_seed", rows)
    write("scorecard", list(average(rows, ("arm", "scope"))))
    write("unresolved_by_seed", checks)
    write("unresolved", list(average(checks, ("arm", "scope", "subset"))))
    print(len(runs), "audited runs,", sum(r["rechecked"] for r in runs), "matched prior executions")


if __name__ == "__main__":
    main()
