"""A common metric ledger for all audited policy decisions, using published CSVs."""

import argparse
import csv
import json
from collections import defaultdict
from functools import cache
from math import ceil, isclose
from pathlib import Path
from statistics import geometric_mean, mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "measurement/brain"
OUT = ROOT / "producer"
PHASES = {
    "groups": ("head", "isolated", "gates", "selectors"),
    "dual": ("later",),
    "producer": ("later_runs",),
}


@cache
def rows(stem):
    with (ROOT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def dump(stem, items):
    with (OUT / (stem + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def lookup(stem, key, **cond):
    v = {int(float(r[key])) for r in rows(stem) if all(r[k] == str(a) for k, a in cond.items())}
    assert len(v) == 1, (stem, key, cond, v)
    return v.pop()


def cost(a):
    if a == "fast":
        return 0
    if a == "conventional":
        return lookup("../traversal/hardware", "bits", component="total")
    p = {"packing": "packed"}
    adaptive = {**p, "on_return": 1}
    base = lookup("routing/blocks/cost", "base_bits", **adaptive) + lookup(
        "routing/blocks/cost", "return_bits", **adaptive
    )
    if a == "adaptive":
        return lookup("routing/blocks/cost", "bits", **adaptive)
    if a in ("single", "store4", "three", "four"):
        part = lambda name: lookup("lists/storage", "total_bits", arm=name, placement="L2", **p)
        base += part("single" if a == "single" else "four") - part("pair")
        if a in ("store4", "three"):
            # A 4-way store may expose just two or three links to the grant
            # cache and decision pipe. Above width one the next index is shared.
            width = {"store4": 2, "three": 3}[a]
            lane = sum(
                lookup("lists/storage_detail", "bits", arm="pair", placement="L2", component=k, **p)
                for k in ("cache_siblings", "decision_siblings")
            )
            base -= (4 - width) * lane

    # Charge the full original queue, tag and operand capacity. Deduct
    # removed weight images only. Count local attention as additional state.
    def image(k):
        return lookup("storage", "bits", component=k, selected=1, cache_only=0, **p)

    if a in ("no_gate", "no_root_gate", "quick_rules"):
        base -= image("route_weights")
    if a in ("no_gate", "no_local_gate", "quick_rules", "b_only", "exposed_gate", "joint"):
        base -= lookup("routing/storage", "local_model", arm="pooled_root", **p)
    if a in ("exposed_gate", "joint"):
        base += 8 * lookup("dual/gate/selected", "model_bytes")
    if a in ("quick_rules", "b_only"):
        base -= image("spatial_weights")
    if a == "quick_rules":
        base -= image("attention_weights")
    if a in ("attention1", "attention2", "both_heads"):
        base += 8 * lookup(
            "routing/attention/selected",
            "bytes",
            family="attention1" if a == "attention1" else "attention2",
        )
    if a in ("h2", "h4", "both_heads"):
        original = lookup("producer/cost", "bytes", heads=1)
        assert original * 8 == image("attention_weights") + image("scratch")
        base += (lookup("producer/cost", "bytes", heads=4 if a == "h4" else 2) - original) * 8
    if a not in (
        "joint",
        "split",
        "constant",
        "uniform",
        "charged",
        "short",
        "shared",
        "one",
        "two",
    ):
        return base
    policies = json.loads((ROOT / "dual/policy.json").read_text())
    best = next(r["family"] for r in rows("dual/screen") if int(r["heads"]))
    which = {
        "joint": best,
        "split": best,
        "constant": "shared",
        "uniform": "two",
        "charged": "two",
        "short": "two",
    }.get(a, a)
    if which in policies:
        d = policies[which]
        base += 8 * lookup("dual/cost", "bytes", heads=d["heads"], width=d["width"])
    return base


def number(r, k):
    return float(r.get(k) or 0)


def key(r):
    return (r["arm"], r["seed"], r["window"])


def load(section):
    group_cov = {}
    families = {}
    data = defaultdict(dict)
    for s, phases in PHASES.items():
        for phase in phases:
            stem = s + "/" + phase
            if s == "groups":
                for r in rows(stem + "_groups_by_seed"):
                    c = group_cov.setdefault(key(r), defaultdict(int))
                    for k in ("timely", "original", "gained", "lost", "rescued", "gap"):
                        c[k] += int(r[k])
            stamps = stem + "_audit"
            for r, check in zip(rows(stem), rows(stamps), strict=True):
                assert key(r) == key(check) and r["run"].endswith(check["manifest"][:16])
                a, seed, w = key(r)
                if a in ("replay", "control"):
                    continue
                if s == "groups":
                    q = group_cov[key(r)]
                    r.update(
                        timely=q["timely"],
                        original_misses=q["original"],
                        gained=q["gained"],
                        lost=q["lost"],
                        gained_from_residual=q["rescued"],
                        reference_residual=q["gap"],
                    )
                else:
                    r.update(check)
                assert (seed, w) not in data[a]
                data[a][seed, w] = r
                families[a] = s
        if s == section:
            break
    return families, data


def ratio(x, y):
    return 100 * x / y if y else ""


def summarize(section):
    families, data = load(section)
    windows = sorted({w for s, w in data["fast"]})
    seeds = sorted({s for s, w in data["fixed"]}, key=int)
    results = []
    storage = []
    for a, series in data.items():
        n = cost(a)
        storage.append(
            {"study": families[a], "arm": a, "packed_bits": n, "packed_bytes": ceil(n / 8)}
        )
        fits = sorted({s for s, w in series}, key=int)
        assert len(series) == len(fits) * len(windows)
        assert fits == seeds or (len(fits) == 1 and a in ("fast", "conventional", "quick_rules"))
        for seed in fits:
            for scope in ["all", *windows]:
                ws = windows if scope == "all" else [scope]
                samples = [series[seed, w] for w in ws]

                def total(k):
                    return sum(number(r, k) for r in samples)

                def combined(k):
                    return sum(total(k + "_" + u) for u in ("stride", "spp", "btu"))

                def paired(name, k):
                    return 100 * (
                        geometric_mean(
                            number(x, k) / number(data[name]["0", x["window"]], k) for x in samples
                        )
                        - 1
                    )

                hits, issued, late = (combined(k) for k in ("used", "issued", "late"))
                for r in samples:
                    fast = data["fast"]["0", r["window"]]
                    assert int(r["load_commits"]) == int(fast["load_commits"])
                    assert int(r["original_misses"]) == int(fast["original_misses"])
                    assert int(r["timely"]) - int(fast["timely"]) == int(r["gained"]) - int(
                        r["lost"]
                    )
                r = {
                    "study": families[a],
                    "arm": a,
                    "scope": scope,
                    "seed": seed,
                    "ipc_vs_d32": paired("conventional", "ipc"),
                    "ipc_vs_fast": paired("fast", "ipc"),
                    "dram_vs_d32": paired("conventional", "dram_bytes_per_ki"),
                    "dram_vs_fast": paired("fast", "dram_bytes_per_ki"),
                    "elapsed": total("cycles"),
                    "pending": total("rob_pending"),
                    "acc": ratio(hits, issued),
                    "timeliness": ratio(hits, hits + late),
                    "slow_acc": ratio(total("used_btu"), total("issued_btu")),
                    "slow_timeliness": ratio(
                        total("used_btu"), total("used_btu") + total("late_btu")
                    ),
                    "coverage": ratio(total("timely"), total("original_misses")),
                    "recovery": ratio(total("gained_from_residual"), total("reference_residual")),
                    "gained": total("gained"),
                    "lost": total("lost"),
                    "net": total("gained") - total("lost"),
                    "issues": issued,
                    "slow_issues": total("issued_btu"),
                    "macs_per_load": total("learned_macs") / total("load_commits"),
                    "mac_drops": total("learned_mac_drops"),
                    "issue_full": total("issue_full"),
                    "translation_misses": total("xlat_misses"),
                    "translation_rejects": total("xlat_rejected"),
                    "l2_mshr_blocked_per_ki": total("l2_mshr_blocked_cycles_per_ki") / len(ws),
                    "read_queue": total("controller_avg_read_queue") / len(ws),
                }
                results.append(r)
    suffix = "" if section == "producer" else "_" + section
    dump("footprint" + suffix, storage)
    dump("comparison_by_seed" + suffix, results)
    summary = []
    for a in data:
        for scope in ["all", *windows]:
            group = [r for r in results if r["arm"] == a and r["scope"] == scope]
            row = {
                "study": families[a],
                "arm": a,
                "scope": scope,
                "seeds": len(group),
                "runs": len(group) * (len(windows) if scope == "all" else 1),
                "bytes": ceil(cost(a) / 8),
            }
            for k in list(group[0])[4:]:
                v = [r[k] for r in group if r[k] != ""]
                row[k] = mean(v) if len(v) == len(group) else ""
                row[k + "_sd"] = stdev(v) if len(v) == len(group) and len(v) > 1 else ""
            summary.append(row)
        sub = [r for r in summary if r["arm"] == a and r["scope"] != "all"]
        suite = next(r for r in summary if r["arm"] == a and r["scope"] == "all")
        suite["windows_ahead"] = sum(r["ipc_vs_d32"] > 0 for r in sub)
        suite["worst_ipc_vs_d32"] = min(r["ipc_vs_d32"] for r in sub)
        if families[a] == "groups":
            q = next(r for r in rows("groups/scorecard") if r["arm"] == a and r["scope"] == "all")
        else:
            q = next(
                r
                for r in rows(families[a] + "/results")
                if r["arm"] == a and r["scope"] == "all"
            )
        for k, m in (
            ("ipc_vs_d32", "ipc_vs_conventional"),
            ("coverage", "coverage"),
            ("net", "net"),
            ("acc", "all_accuracy"),
        ):
            assert isclose(suite[k], float(q[m]), abs_tol=1e-8), (a, k, suite[k], q[m])
    dump("comparison" + suffix, summary)
    print("verified", len(data), "policies across", len(windows), "windows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", choices=PHASES, default="producer")
    section = p.parse_args().through
    summarize(section)
