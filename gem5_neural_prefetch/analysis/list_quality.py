"""Compute packet precision, demand coverage and timeliness with separate denominators."""

from brain_results import group, means, number
from list_results import exact, key
from list_trials import RESULT, ROOT, read
from online_runs import windows, write
from warning_extract import FAST, TABLE


def measures(packets, demands, units):
    def count(name):
        return sum(number(p, name + "_" + unit) for p in packets for unit in units)

    issues, used, late = map(count, ("issued", "used", "late"))

    def total(name):
        return sum(int(r[name]) for r in demands)

    n = total("original_misses")
    gap = total("reference_residual")
    assert issues and n and used + late
    assert total("net") == total("gained") - total("lost")
    return {
        "issues": issues,
        "first_uses": used,
        "late_merges": late,
        "accuracy": 100 * used / issues,
        "demand_match": 100 * (used + late) / issues,
        "timeliness": 100 * used / (used + late),
        "late_per_issue": 100 * late / issues,
        "original_misses": n,
        "timely": total("timely"),
        "late": total("late"),
        "miss": total("miss"),
        "other": total("other"),
        "coverage": 100 * total("timely") / n,
        "fast_gaps": gap,
        "recovered": total("gained_from_residual"),
        "gap_coverage": 100 * total("gained_from_residual") / gap,
        "gained": total("gained"),
        "lost": total("lost"),
        "net": total("net"),
        "coverage_change_pp": 100 * total("net") / n,
    }


def collect():
    old = read(ROOT / "full.csv")
    control = read(ROOT / "control.csv")
    active = read(RESULT / "later.csv")
    cases = (
        [r for r in control if r["arm"] in ("fast", "conventional")]
        + [r for r in old if r["arm"] in ("joint", "b_only")]
        + [r for r in active if r["arm"] != "legacy"]
    )
    timing = read(ROOT / "coverage.csv") + read(RESULT / "coverage.csv")
    if (RESULT / "ablation_coverage.csv").exists():
        cases.extend(read(RESULT / "ablation.csv"))
        timing.extend(read(RESULT / "ablation_coverage.csv"))
    for r in read(ROOT.parent / "traversal/results/windows.csv"):
        w = r["workload"] + "__o" + r["offset"]
        if r["arm"] == TABLE and w in windows():
            assert r["reference"] == FAST
            timing.append({**r, "arm": "conventional", "window": w, "seed": "0"})
    measured = exact(timing)
    out = []
    for (arm, s), runs in group(cases, "arm", "seed").items():
        assert len(runs) == len(windows()) and {r["window"] for r in runs} == set(windows())
        for scope in ["all", "no_pr", "no_bc", *windows()]:
            rows = [
                r
                for r in runs
                if scope in ("all", r["window"])
                or (scope == "no_pr" and "_pr_" not in r["window"])
                or (scope == "no_bc" and "_bc_" not in r["window"])
            ]
            demand = [measured[key(r)] for r in rows]
            for event in demand:
                fast = measured["fast", "0", event["window"]]
                for k in ("original_misses", "reference_residual"):
                    assert event[k] == fast[k]
                assert int(event["timely"]) - int(fast["timely"]) == int(event["net"])
            for unit, parts in (("all", ["stride", "spp", "btu"]), ("supplement", ["btu"])):
                if arm == "fast" and unit == "supplement":
                    continue
                out.append(
                    {
                        "arm": arm,
                        "seed": s,
                        "scope": scope,
                        "unit": unit,
                        **measures(rows, demand, parts),
                    }
                )
    write(RESULT / "quality_by_seed.csv", out)
    result = list(means(out, ["arm", "scope", "unit"], list(out[0])[4:]))
    write(RESULT / "quality.csv", result)
    for r in result:
        if r["scope"] == "all" and (r["unit"] == "supplement" or r["arm"] == "fast"):
            print(
                r["arm"],
                *(
                    round(r[k], 3)
                    for k in (
                        "accuracy",
                        "timeliness",
                        "coverage",
                        "gap_coverage",
                        "gained",
                        "lost",
                        "net",
                    )
                ),
            )


if __name__ == "__main__":
    collect()
