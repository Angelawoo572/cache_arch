"""Audit the frozen producer-position screen and report paired live gem5 results."""

import argparse
from functools import lru_cache
from hashlib import sha256
from math import isclose
from statistics import geometric_mean

import route_adaptive
from brain_results import change, group, means, number
from list_results import key
from route_lead import baseline, early_reference
from route_lead import choices as lead_choices
from route_lead_results import REFERENCES, check_screen, checked, paired, table
from route_position import choices
from route_results import ratio, scopes
from route_trials import OUT, load, write

COUNTERS = ("queries", "reused", "pending", "fallback", "macs", "fresh", "shift", "cycles", "steps")


@lru_cache(maxsize=1)
def images():
    rows = table("positions/check")
    reference, _ = baseline()
    assert len({r["input_sha256"] for r in rows}) == 1
    for r in rows:
        assert int(r["mismatches"]) == 0 and int(r["rows"]) > 0
        raw = (OUT / "positions" / r["path"]).read_bytes()
        assert sha256(raw).hexdigest() == r["image_sha256"]
        header, body = raw.decode().split("\n", 1)
        tag, n, lead, *fields = header.split()
        assert tag == "positions1" and int(lead) == reference
        assert fields[-3:] == [r[k] for k in ("macs", "ii", "latency")]
        r["leads"] = list(map(int, fields[:-3]))
        assert len(r["leads"]) == int(n) and reference in r["leads"]
        assert sum(int(r[f"d{d}"]) for d in r["leads"]) == int(r["rows"])
        if r["kind"] == "fixed":
            tag, fixed = body.split()
            assert tag == "fixed1" and int(fixed) in r["leads"]
            r["fixed"] = int(fixed)
    index = {(r["kind"], r["seed"]): r for r in rows}
    assert len(index) == len(rows)
    return index


def verify_position(row, params, adaptive=False):
    assert all(row[k] == str(v) for k, v in params.items()), key(row)
    c = {k: int(row.get("learned_pos_" + k) or 0) for k in COUNTERS}
    assert c["queries"] == c["reused"] + c["fresh"] + c["fallback"], key(row)
    assert c["pending"] <= c["fallback"] and c["shift"] <= c["queries"] - c["fallback"], key(row)
    assert c["macs"] <= number(row, "learned_mac_a")
    kind = params["kind"]
    if kind == "base":
        assert not any(c.values())
        return
    if not params["reuse"]:
        assert not c["reused"] and not c["pending"]
    if adaptive:
        conf = load("blocks/choice.json")
        omit = row["window"].split("_")[1] if row["arm"] == route_adaptive.OMIT else ""
        _, matched = route_adaptive.verified_image(int(row["seed"]), omit)
        image = dict(matched, leads=conf["actions"])
        assert conf["model"]["kind"] == kind
        assert number(row, "learned_return_position") <= c["reused"]
        if not params["on_return"]:
            assert not number(row, "learned_return_plans")
    else:
        image = images()[kind, "0" if kind == "fixed" else row["seed"]]
    if kind == "fixed":
        assert c["queries"] == c["fresh"] and not c["macs"] and not c["cycles"]
        assert c["steps"] == image["fixed"] * c["queries"]
        return
    assert min(image["leads"]) * c["queries"] <= c["steps"] <= max(image["leads"]) * c["queries"]
    assert c["macs"] == c["fresh"] * int(image["macs"])
    # Wait for the shared unit is included above the two feature cycles.
    assert c["cycles"] >= c["fresh"] * (int(image["latency"]) + 2)


def check_positions(phase="position"):
    """Cross-check the reference binary, Fast comparisons and the selected parameter sets."""
    adaptive = phase == "adaptive"
    options = route_adaptive.choices if adaptive else choices
    lock = load(phase + ".json")
    design = options(phase + "_early")
    assert lock["reference"] == "repeat_" + phase
    assert lock["arms"] == options(phase)
    if adaptive:
        assert lock["overall"] in {r["arm"] for r in route_adaptive.global_order()}
        assert lock["arms"][route_adaptive.OMIT] == design[lock["selected"]]
    assert all(design[a] == p for a, p in lock["arms"].items() if a != route_adaptive.OMIT)
    assert design[lock["selected"]]["kind"] in ("mlp", "one", "two")
    assert lock["selected"] in lock["arms"]
    watch = load("observation.json")
    assert watch["settings"] == load("policy.json")["arms"]["pooled_root"]
    prior, _ = checked("watch", early=True)
    runs, _ = checked(phase + "_early", design, early=True)
    ranking = table(phase + "_early_ranking")
    assert lock["early"] in design
    assert len(ranking) == len(design) and {r["arm"] for r in ranking} == set(design)
    fields = (
        "online_ticks",
        "dram_bytes",
        "issued_btu",
        "used_btu",
        "late_btu",
        "issued_stride",
        "issued_spp",
        "load_wait_roi_ticks",
        "l2_miss_service_ticks",
        "l2_miss_busy_ticks",
        "l2_miss_parallel_ticks",
        "xlat_hits",
        "xlat_misses",
        "xlat_rejected",
    )
    refs = early_reference()
    for (arm, seed, w), r in runs.items():
        verify_position(r, design[arm], adaptive)
        assert isclose(float(r["fast_ipc"]), refs[w])
        if arm == lock["reference"]:
            old = prior[watch["arm"], seed, w]
            assert r["wait_sha256"] == old["wait_sha256"]
            for k in (*fields, *(k for k in old if k.startswith("learned_"))):
                assert number(r, k) == number(old, k), (w, k)
    by_arm = group(runs.values(), "arm")
    for item in ranking:
        rows = by_arm[(item["arm"],)]
        ratios = [float(r["ipc"]) / refs[r["window"]] for r in rows]
        assert int(item["wins"]) == sum(x > 1 for x in ratios)
        assert isclose(float(item["ipc_ratio"]), geometric_mean(ratios))
        assert isclose(float(item["worst_ratio"]), min(ratios))
    return next(iter(runs.values()))["executable"]


def positions(rows):
    # Pending queries are already counted as fallbacks. The lead sum includes
    # every decision, while the additional latency is charged on fresh work.
    c = {k: sum(int(r.get("learned_pos_" + k) or 0) for r in rows) for k in COUNTERS}
    q = c["queries"]
    result = {"pos_" + k: v for k, v in c.items()}
    result.update(
        pos_reuse_pct=ratio(c["reused"], q, 100),
        pos_fresh_pct=ratio(c["fresh"], q, 100),
        pos_pending_pct=ratio(c["pending"], q, 100),
        pos_fallback_pct=ratio(c["fallback"], q, 100),
        pos_shift_pct=ratio(c["shift"], q, 100),
        pos_cycles_per_fresh=ratio(c["cycles"], c["fresh"]),
        pos_cycles_per_query=ratio(c["cycles"], q),
        pos_macs_per_query=ratio(c["macs"], q),
        pos_steps_per_query=ratio(c["steps"], q),
    )
    return result


def contrast(rows, runs, base, label):
    """Pair the position experiment to the fixed choice and the prior live winner."""
    ref = [runs[base, r["seed"], r["window"]] for r in rows]
    pairs = list(zip(rows, ref, strict=True))
    assert all(r["period"] == p["period"] for r, p in pairs)
    period = int(rows[0]["period"])

    def diff(k):
        return [int(r[k]) - int(p[k]) for r, p in pairs]

    ticks = diff("online_ticks")
    wins = sum(d < 0 for d in ticks)
    return {
        "ipc_vs_" + label: change(rows, ref, "ipc"),
        "dram_vs_" + label: change(rows, ref, "dram_bytes_per_ki"),
        "cycles_vs_" + label: sum(ticks) / period,
        "wait_vs_" + label: sum(diff("load_wait_roi_ticks")) / period,
        "wins_vs_" + label: wins,
        "ties_vs_" + label: ticks.count(0),
        "win_pct_vs_" + label: 100 * wins / len(rows),
    }


def report(adaptive=False):
    scaled, spacing = baseline()
    default = {"scaled": scaled, "spacing": spacing}
    runs, coverage, settings = {}, {}, {}
    phases = ["control", "held", "lead", "advance", "position"]
    if adaptive:
        phases.append("adaptive")
    for phase in phases:
        arms = None
        if phase in ("lead", "advance"):
            arms = lead_choices(phase)
            build = check_screen(phase)
        elif phase in ("position", "adaptive"):
            arms = choices(phase) if phase == "position" else route_adaptive.choices(phase)
            build = check_positions(phase)
        data, cov = checked(phase, arms)
        for k, r in data.items():
            arm = r["arm"]
            if arms is None:
                if arm not in REFERENCES:
                    continue
                params = default if arm in ("original", "pooled_root") else {}
            else:
                assert r["executable"] == build
                params = arms[arm]
                if phase in ("position", "adaptive"):
                    verify_position(r, params, phase == "adaptive")
                    params = {**default, **params}
                else:
                    assert all(int(r[tag]) == v for tag, v in params.items())
            assert k not in runs
            settings[arm] = {"phase": phase, **params}
            runs[k], coverage[k] = r, cov[k]

    extra = {"prior": load("advance.json")["overall"]}
    if "pos_fixed" in settings:
        extra["pos_fixed"] = "pos_fixed"
    if adaptive:
        assert load("adaptive.json")["overall"] in settings
        extra["timely_head"] = load("position.json")["selected"]
        extra["wait_head"] = load("adaptive.json")["selected"]
    records = []
    for (arm, seed), items in group(runs.values(), "arm", "seed").items():
        for r in items:
            c = coverage[key(r)]
            fast = coverage["fast", "0", r["window"]]
            for col in ("loads", "original_misses", "reference_residual", "reference_timely"):
                assert c[col] == fast[col]
        for scope, rows in scopes(items):
            out = {"arm": arm, "scope": scope, "seed": seed, "windows": len(rows)}
            out.update(paired(rows, runs, coverage))
            if settings[arm]["phase"] in ("position", "adaptive"):
                if settings[arm]["phase"] == "adaptive":
                    match = f"wait_reuse_s{settings[arm]['spacing']}"
                    if arm.startswith("wait_return_") and match in settings:
                        out.update(contrast(rows, runs, match, "reuse"))
                    for z in (
                        "events",
                        "busy",
                        "lookup",
                        "plans",
                        "position",
                        "wait_position",
                        "skip",
                        "disagree",
                    ):
                        out["return_" + z] = sum(number(r, "learned_return_" + z) for r in rows)
                out.update(positions(rows))
                for label, base in extra.items():
                    out.update(contrast(rows, runs, base, label))
            records.append(out)

    measures = list(
        dict.fromkeys(k for r in records for k in r if k not in ("arm", "scope", "seed"))
    )
    groups = group(records, "arm", "scope")
    totals, by_window = [], []
    for row in means(records, ["arm", "scope"], measures):
        batch = groups[row["arm"], row["scope"]]
        row.update(settings[row["arm"]])
        row["pairs"] = sum(r["windows"] for r in batch)
        for base in (*REFERENCES, "commit", "reuse", *extra):
            if "ipc_vs_" + base in row:
                row["paired_wins_vs_" + base] = sum(r["wins_vs_" + base] for r in batch)
                row["positive_seeds_vs_" + base] = sum(r["ipc_vs_" + base] > 0 for r in batch)
        (by_window if row["scope"].startswith("gap_") else totals).append(row)
    prefix = "adaptive" if adaptive else "position"
    write(OUT / (prefix + "_seeds.csv"), [{**r, **settings[r["arm"]]} for r in records])
    write(OUT / (prefix + "_summary.csv"), totals)
    write(OUT / (prefix + "_windows.csv"), by_window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true")
    report(parser.parse_args().adaptive)
