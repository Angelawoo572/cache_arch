"""Check the fixed-instruction trials and compute matched changes across seeds."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean

from brain_results import STUDY, change, group, means, number
from list_trials import HELD, RESULT, ROOT, SEEDS, read, schedule
from online_runs import windows, write

KEYS = ("arm", "seed", "window")
OLD = ("joint", "b_only")
REFS = ("fast", "conventional", *OLD, "one_line", "toggle_a", "l2")
ACTIONS = ("a_only", "b_only", "both", "neither")
FLOW = [
    "loads",
    "edges",
    "bypassed",
    "local_eligible",
    "shared_eligible",
    "linked_scored",
    "local_scored",
    "shared_scored",
    "pass_a",
    "pass_b",
    "pass_pair",
    "a_only",
    "b_only",
    "both",
    "neither",
    "evaluated",
    "reused",
    "a_evaluated",
    "abstain",
    "local_plans",
    "root_plans",
    "local_sent",
    "roots_sent",
    "children_sent",
    "use_local",
    "use_child",
    "use_root",
    "indicator_drops",
    "decision_drops",
    "a_drops",
    "mac_drops",
    "macs",
    "mac_indicator",
    "mac_a",
    "mac_b",
    "mac_wait",
    "extra_lookup_cycles",
    "multi_edges",
    "other_lead",
    "capped",
    "list_eligible",
    "list_scored",
    "list_granted",
    "authorized_links",
    "list_plans",
    "list_reads",
    "list_children",
    "list_duplicates",
]
COVER = [
    "original_misses",
    "reference_timely",
    "timely",
    "gained",
    "lost",
    "net",
    "late",
    "miss",
    "other",
    "gained_from_residual",
    "gained_from_other",
    "residual_now",
    "marked_l2",
    "merged_l2",
    "marked_l3",
    "merged_l3",
    "llc_with_private_timely",
    "llc_with_private_miss",
    "llc_with_private_late",
    "llc_with_private_other",
    "any_mark",
    "all_net",
    "all_marked_l3",
    "all_merged_l3",
]
PRESSURE = [
    "l2_mshr_blocked_cycles_per_ki",
    "l3_mshr_blocked_cycles_per_ki",
    "controller_avg_read_queue",
    "controller_avg_write_queue",
    "l2_demand_misses_per_ki",
    "l3_demand_misses_per_ki",
    "l2_replacements_ki",
    "l3_replacements_ki",
    "l2_demand_miss_cycles",
    "l3_demand_miss_cycles",
]


def key(row):
    return tuple(row[k] for k in KEYS)


def exact(rows):
    out = {key(r): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate run")
    return out


def verify(row, measure=20_000_000, warmup=5_000_000):
    def n(name):
        return int(row.get(name) or 0)

    assert n("roi_insts") == measure and n("warmup") == warmup
    assert math.isclose(float(row["ipc"]) * float(row["cycles"]), n("roi_insts"))
    assert n("online_ticks") == n("period") * float(row["cycles"])
    assert n("learned_macs") == sum(n("learned_mac_" + k) for k in ("a", "b", "indicator"))
    assert n("learned_max_mac_queue") <= 8
    assert sum(n("learned_" + k) for k in ACTIONS) == n("learned_local_scored") + n(
        "learned_linked_scored"
    ) - n("learned_shared_scored")
    assert n("learned_both") <= n("learned_pass_pair") <= n("learned_shared_scored")
    assert n("learned_list_granted") <= n("learned_list_scored")
    assert n("issued_btu") == sum(
        n(f"learned_{name}_sent") for name in ("local", "roots", "children")
    )
    if not row.get("ml_leaf_level"):
        return
    place = row["placement"]
    assert n("ml_root_level") == (3 if place == "LLC" else 2)
    assert n("ml_leaf_level") == (2 if place == "L2" else 3)
    assert sum(n(f"ml_field_reads_l{i}") for i in (1, 2, 3)) == n("reads")
    for counter in ("issued", "filled", "late", "used", "unused"):
        name = counter + "_btu"
        assert n(name) == n(name + "_l2") + n(name + "_l3"), (row["run"], name)
    for j in (2, 3):
        assert n(f"issued_btu_l{j}") == sum(
            n(f"ml_{k}_l{j}") for k in ("local", "roots", "children")
        )
    if place == "LEAF":
        assert n("ml_local_l2") == n("ml_roots_l3") == 0
    else:
        assert n("issued_btu_l3" if place == "L2" else "issued_btu_l2") == 0


def image_digest(manifest, row):
    """Compare content even though each arm uses a different descriptor path."""
    argv = manifest["args"]
    desc = Path(argv[argv.index("--neural-config") + 1])
    digest = manifest["sha256"]
    assert hashlib.sha256(desc.read_bytes()).hexdigest() == digest[str(desc)]
    normalized = desc.read_text().split()
    for i, part in enumerate("abc", 1):
        if normalized[i] == "off":
            continue
        path = STUDY / normalized[i]
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        assert fingerprint == digest[str(path)]
        original = ROOT / part / "models" / f"full_{row['seed']}.txt"
        if part == "c":
            # Lifetime and two score thresholds are the only editable fields.
            expected, current = original.read_text().splitlines(), path.read_text().splitlines()
            assert expected[2:] == current[2:]
            for line, allowed in [(0, {4}), (1, {4, 5})]:
                for j, (a, b) in enumerate(
                    zip(expected[line].split(), current[line].split(), strict=True)
                ):
                    assert j in allowed or a == b
        else:
            assert original.read_bytes() == path.read_bytes()
        normalized[i] = fingerprint
    return hashlib.sha256(" ".join(normalized).encode()).hexdigest()


def audit(row, phase):
    path = STUDY / row["run"]
    raw = (path / "complete.json").read_bytes()
    manifest = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    assert path.name == sha[:16] and all(manifest[k] == row[k] for k in ("arm", "window"))
    d = path / "m5out"
    counter = (d / "m9.json").read_bytes()
    assert all(int(row[k]) == v for k, v in json.loads(counter).items())
    stats = (d / "stats.txt").read_bytes()
    audit = {
        "phase": phase,
        **{k: row[k] for k in KEYS},
        "manifest": sha,
        "policy_sha256": image_digest(manifest, row),
        "counters": hashlib.sha256(counter).hexdigest(),
        "stats": hashlib.sha256(stats).hexdigest(),
    }
    for block in stats.decode().split("Begin Simulation Statistics")[1:]:
        body, end, _ = block.partition("End Simulation Statistics")
        if not end:
            continue
        fields = {}
        for line in body.splitlines():
            tokens = line.partition("#")[0].split()
            if len(tokens) >= 2 and (
                tokens[0] == "simInsts" or tokens[0].startswith("board.cache_hierarchy.l")
            ):
                fields[tokens[0]] = float(tokens[1])
        if fields.get("simInsts", 0) >= int(row["roi_insts"]):
            break
    else:
        raise ValueError(f"{d} does not have a complete ROI")
    assert fields["simInsts"] == int(row["stats_instructions"])
    for level in ("l2", "l3"):
        src = "board.cache_hierarchy." + level + "."
        audit[level + "_replacements_ki"] = 1000 * fields[src + "replacements"] / fields["simInsts"]
        audit[level + "_demand_miss_cycles"] = fields[src + "demandAvgMissLatency::total"] / float(
            row["period"]
        )
    return audit


def check(phase, raw):
    rows = read(RESULT / (phase + ".csv"))
    held = phase in HELD
    expected = {
        (a, str(s), w if held else w.split("__")[0] + "__o0"): p
        for a, _, s, p, _ in schedule(phase)
        for w in windows()
    }
    assert set(exact(rows)) == set(expected)
    old = exact(read(ROOT / "full.csv"))
    checks = []
    for r in rows:
        assert expected[key(r)] == r["placement"]
        if phase in ("placement", "labels") or phase in HELD:
            assert r["ml_leaf_level"]
        verify(r)
        if r["arm"] == "legacy":
            original = old["b_only", r["seed"], r["window"]]
            for field in (
                "online_ticks",
                "dram_bytes",
                "issued_btu",
                "issued_stride",
                "issued_spp",
                "learned_macs",
            ):
                assert number(original, field) == number(r, field), (field, key(r))
        if raw:
            record = audit(r, phase)
            checks.append(record)
            r.update(record)
    if raw:
        write(RESULT / (phase + "_audit.csv"), checks)
    elif not raw:
        index = exact(read(RESULT / (phase + "_audit.csv")))
        for r in rows:
            assert r["run"].split("/")[-1] == index[key(r)]["manifest"][:16]
            r.update(index[key(r)])
    if phase in ("placement", "later"):
        candidates = [r for r in rows if r["arm"] in ("l2", "llc", "leaf")]
        for cases in group(candidates, "seed").values():
            assert len({r["policy_sha256"] for r in cases}) == 1
    print(phase, len(rows), "checked", flush=True)
    return rows


def pooled(items):
    def total(k):
        return sum(number(r, k) for r in items)

    def per(num, den, scale=1):
        return scale * total(num) / max(1, total(den))

    out = {k: total("learned_" + k) for k in FLOW}
    decisions = sum(out[k] for k in ACTIONS)
    out.update(
        decisions=decisions,
        ipc=geometric_mean(number(r, "ipc") for r in items),
        dram_ki=geometric_mean(number(r, "dram_bytes_per_ki") for r in items),
        mac_util_pct=per("learned_macs", "cycles", 100 / 32),
        busy_pct=per("learned_busy", "cycles", 100),
        decision_cycles=total("learned_decision_cycles") / max(decisions, 1),
        issuer_mean=per("btu_q_sum", "pressure_samples"),
        mac_per_load=per("learned_macs", "learned_loads"),
        a_sent_pct=per("learned_local_sent", "issued_btu", 100),
        a_abstain_pct=per("learned_abstain", "learned_a_evaluated", 100),
        a_grant_pct=100 * (out["a_only"] + out["both"]) / max(1, out["local_scored"]),
        b_grant_pct=100 * (out["b_only"] + out["both"]) / max(1, out["linked_scored"]),
    )
    for k in PRESSURE:
        if all(r.get(k, "") != "" for r in items):
            out[k] = mean(number(r, k) for r in items)
    for k in (
        "issued_btu",
        "used_btu",
        "late_btu",
        "unused_btu",
        "issued_stride",
        "issued_spp",
        "xlat_hits",
        "xlat_misses",
        "xlat_faults",
        "xlat_rejected",
        "xlat_busy",
        "dtb_rdMisses",
        "issue_full",
        "jobs_full",
        "expired",
        "budget_denied_polls",
        "reads",
    ):
        out[k] = total(k)
    for level in ("l2", "l3"):
        out[level + "_in_service"] = per("in_service_" + level + "_sum", "pressure_samples")
        out[level + "_full_pct"] = per("full_" + level + "_samples", "pressure_samples", 100)
        if "ml_leaf_level" in items[0]:
            for stem in (
                "ml_committed_hits",
                "ml_committed_late",
                "ml_roots",
                "ml_local",
                "ml_children",
                "issued_btu",
                "used_btu",
                "late_btu",
                "unused_btu",
                "ml_field_reads",
            ):
                out[stem + "_" + level] = total(stem + "_" + level)
    return out


def consumer_pairs(rows):
    """Follow the top consumers identified before this test at the same sites."""
    sites = {(r["window"], r["seed"], r["arm"], r["pc"]): r for r in read(RESULT / "sites.csv")}
    live = exact(rows)
    results = []
    # The prior study chose the sites on one seed. Keep these fixed and
    # revisit each PC on every new training seed.
    import itertools

    for site, seed in itertools.product(read(ROOT / "fanout/site.csv"), SEEDS):
        if int(site["rank"]) > 2:
            continue
        w, s, pc = site["window"], str(seed), site["consumer_pc"]
        actual = live["l2", s, w]
        before = live["one_line", s, w]
        case = {"seed": s, **{k: site[k] for k in ("window", "producer_pc", "consumer_pc", "rank")}}
        for arm in ("l2", "one_line", "toggle_a", "llc", "leaf"):
            record = sites[w, s, arm, pc]
            for field in ("timely", "lost", "gained", "residual_now", "marked_l2", "marked_l3"):
                case[arm + "_" + field] = int(record[field])
        for field in ("timely", "residual_now"):
            case["list_change_" + field] = case["l2_" + field] - case["one_line_" + field]
        case["window_ipc_list"] = float(actual["ipc"])
        case["window_ipc_one"] = float(before["ipc"])
        for name in (
            "list_eligible",
            "list_scored",
            "list_granted",
            "list_reads",
            "list_children",
            "list_duplicates",
        ):
            case["window_" + name] = int(number(actual, "learned_" + name))
        results.append(case)
    write(RESULT / "consumers.csv", results)


def held(rows):
    coverage = exact(read(RESULT / "coverage.csv"))
    consumer_pairs(rows)
    assert set(coverage) == set(exact(rows))
    refs = exact(
        read(ROOT / "control.csv") + [r for r in read(ROOT / "full.csv") if r["arm"] in OLD] + rows
    )
    data = []
    for (arm, s), runs in group(rows, "arm", "seed").items():
        if arm == "legacy":
            continue
        for scope, subset in [
            ("all", runs),
            ("no_pr", [x for x in runs if "_pr_" not in x["window"]]),
            ("no_bc", [x for x in runs if "_bc_" not in x["window"]]),
            ("no_bfs_cc", [x for x in runs if x["window"].split("_")[1] not in ("bfs", "cc")]),
        ] + [(x["window"], [x]) for x in runs]:
            summary = {
                "arm": arm,
                "seed": s,
                "scope": scope,
                "windows": len(subset),
                **pooled(subset),
            }
            for base in REFS:
                matching = [
                    refs[base, "0" if base in ("fast", "conventional") else s, r["window"]]
                    for r in subset
                ]
                summary["ipc_vs_" + base] = change(subset, matching, "ipc")
                summary["dram_vs_" + base] = change(subset, matching, "dram_bytes_per_ki")
                summary["wins_vs_" + base] = sum(
                    number(i, "ipc") > number(j, "ipc")
                    for i, j in zip(subset, matching, strict=True)
                )
            for name in COVER:
                summary[name] = sum(int(coverage[key(x)][name]) for x in subset)
            assert summary["net"] == summary["gained"] - summary["lost"]
            assert (
                summary["any_mark"]
                == summary["timely"] + summary["marked_l3"] - summary["llc_with_private_timely"]
            )
            data.append(summary)
    write(RESULT / "seeds.csv", data)
    measures = [k for k in data[0] if k not in ("arm", "seed", "scope")]
    result = list(means(data, ["arm", "scope"], measures))
    write(RESULT / "summary.csv", [r for r in result if not r["scope"].startswith("gap_")])
    write(RESULT / "windows.csv", [r for r in result if r["scope"].startswith("gap_")])
    for row in result:
        if row["scope"] == "all":
            print(
                row["arm"],
                *(
                    round(row[k], 4)
                    for k in (
                        "ipc_vs_fast",
                        "dram_vs_fast",
                        "ipc_vs_conventional",
                        "ipc_vs_l2",
                        "net",
                        "marked_l3",
                    )
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="verify original manifests, counters and statistics"
    )
    parser.add_argument(
        "--phase", choices=("early", "price", "placement", "labels", "check", "later")
    )
    args = parser.parse_args()
    screening = []
    for phase in [args.phase] if args.phase else ["early", "price", "placement", "later"]:
        data = check(phase, args.audit)
        if phase == "later":
            held(data)
        elif phase != "check":
            screening.extend(
                {"phase": phase, "arm": arm, **pooled(group_rows)}
                for (arm,), group_rows in group(data, "arm").items()
            )
    if not args.phase:
        write(RESULT / "screen.csv", screening)


if __name__ == "__main__":
    main()
