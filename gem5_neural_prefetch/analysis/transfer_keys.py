"""Test B's producer choices on intact NoPF recordings, without retraining.

The current load's observed L2 miss replaces Fast-gap feedback. Labels are
later exact byte-address matches, with or without a NoPF L2 miss at the
matched consumer. They measure repeatability, not prefetch timeliness or IPC.
"""

import csv
import os
import subprocess
from collections import Counter, defaultdict
from statistics import mean, stdev

import numpy as np
from brain_runs import SEEDS
from np_streams import Capture
from transfer_inputs import ADDED, MICRO, OUT, RAW, ROOT, online
from transfer_links import BLOCK, load

RECORD = np.dtype(
    [(k, "<u8") for k in ("pc", "va", "value", "tick")]
    + [("service", "<u4"), ("width", "u1"), ("miss", "u1"), ("pad", "V2")]
)
SITE = [
    "loads",
    "misses",
    "full_horizon",
    "offers",
    "multi",
    "multi_misses",
    "distinct_pc",
    "distinct_pc_misses",
    "keys",
]
COUNTS = [
    "frames",
    "any_trial",
    "any_match",
    "abstained",
    "abstain_with_match",
    "geo_on_abstain",
    "changed",
    "both",
    "attention_only",
    "geometry_only",
    "both_tried",
    "tried_attention",
    "tried_geometry",
    "separable",
    "separable_answered",
    "separable_attention",
    "separable_geometry",
]
MODELS = [OUT.parent / "b" / "models" / f"full_{seed}.txt" for seed in SEEDS]


def records(window, trace):
    # transfer_links removes large words for its signed address arithmetic.
    # Restore those original bits from S2 before the unsigned hardware transforms.
    source = Capture(ROOT / "raw/runs" / (window + "__nopf") / "capture").stream("load")
    for lo in range(0, len(trace.pc), BLOCK):
        hi = min(lo + BLOCK, len(trace.pc))
        part = slice(lo, hi)
        x = np.zeros(hi - lo, RECORD)
        for field in ("pc", "va", "value", "width", "miss"):
            x[field] = getattr(trace, field)[part]
        x["width"][(x["va"] & 63) + x["width"] > 64] = 0
        masked = (trace.value[part] < 0) & (x["width"] > 0)
        if masked.any():
            x["value"][masked] = source.read(lo, hi)[masked, 4]
        x["tick"] = trace.commit[part]
        service = np.maximum(trace.ready[part] - trace.issue[part], 0)
        x["service"] = (service + trace.period - 1) // trace.period
        yield x


def rate(success, n):
    return 100 * success / n if n else ""


def metrics(r):
    """Report both selectors on identical admissions, then stricter evidence sets."""
    n = r["frames"] - r["abstained"]
    a = r["both"] + r["attention_only"]
    g = r["both"] + r["geometry_only"]
    assert r["attention_only"] + r["geometry_only"] <= r["changed"] <= n
    assert r["separable_answered"] <= r["both_tried"] <= n <= r["frames"]
    assert max(a, g) <= r["any_match"] - r["abstain_with_match"]
    out = {
        "answered": n,
        "attention_hits": a,
        "geometry_hits": g,
        "geometry_all_hits": g + r["geo_on_abstain"],
        "abstain_pct": rate(r["abstained"], r["frames"]),
    }
    # "tried" requires a new root and value for both selected keys.
    # "separable" requires a trial for every key, some hits and some failures.
    for prefix, count, aa, gg in [
        ("", n, a, g),
        ("tried_", r["both_tried"], r["tried_attention"], r["tried_geometry"]),
        (
            "separable_",
            r["separable_answered"],
            r["separable_attention"],
            r["separable_geometry"],
        ),
    ]:
        out[prefix + "attention_pct"] = rate(aa, count)
        out[prefix + "geometry_pct"] = rate(gg, count)
        out[prefix + "delta_pp"] = rate(aa - gg, count)
    return out


def replay(binary, window):
    t = load(window)
    args = [binary, str(t.period), str(len(t.pc)), *MODELS]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for block in records(window, t):
            proc.stdin.write(block.tobytes())
        result, _ = proc.communicate()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, args)

    sites, scores = defaultdict(Counter), defaultdict(Counter)
    for kind, pc, *fields in csv.reader(result.decode().splitlines()):
        for consumer in ("all", hex(int(pc))):
            if kind == "site":
                sites[consumer].update(dict(zip(SITE, map(int, fields), strict=True)))
                continue
            assert kind == "choice"
            fit, distinct, target, *values = map(int, fields)
            label = ("exact", "exact_miss")[target]
            for scope in ("multi", "distinct_pc") if distinct else ("multi",):
                cell = scores[consumer, scope, label, SEEDS[fit]]
                cell.update(dict(zip(COUNTS, values, strict=True)))

    assert sites["all"]["loads"] == len(t.pc) and sites["all"]["misses"] == t.miss.sum()
    census, choices = [], []
    for consumer, counts in sites.items():
        assert (
            counts["distinct_pc"] <= counts["multi"] <= counts["offers"] <= counts["full_horizon"]
        )
        census.append(
            dict(
                window=window,
                consumer=consumer,
                **counts,
                multi_pct_of_offers=rate(counts["multi"], counts["offers"]),
                distinct_pct_of_offers=rate(counts["distinct_pc"], counts["offers"]),
            )
        )
    for (consumer, scope, label, seed), counts in scores.items():
        assert counts["frames"] == sites[consumer][scope]
        if consumer != "all" and not counts["frames"]:
            continue
        choices.append(
            dict(
                window=window,
                consumer=consumer,
                scope=scope,
                label=label,
                seed=seed,
                **counts,
                **metrics(counts),
            )
        )
    return census, choices


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["consumer"] == "all":
            groups[r["window"], r["scope"], r["label"]].append(r)
    for (window, scope, label), fits in groups.items():
        assert {r["seed"] for r in fits} == set(SEEDS) and len(fits) == len(SEEDS)
        row = {"window": window, "scope": scope, "label": label}
        for k in ("frames", "any_trial", "any_match", "separable", "geometry_all_hits"):
            (row[k],) = {r[k] for r in fits}
        for k in (
            "abstained",
            "answered",
            "changed",
            "attention_only",
            "geometry_only",
            "both_tried",
            "separable_answered",
            "attention_pct",
            "geometry_pct",
            "delta_pp",
            "tried_delta_pp",
            "separable_delta_pp",
        ):
            samples = [r[k] for r in fits if r[k] != ""]
            # Keep undefined accuracies blank rather than dropping a seed.
            row[k] = mean(samples) if len(samples) == len(fits) else ""
            row[k + "_sd"] = stdev(samples) if len(samples) == len(fits) else ""
        yield row


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    binary = RAW / "transfer_keys"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            ROOT / "analysis/transfer_keys.cc",
            "-o",
            binary,
        ],
        env={**os.environ, "TMPDIR": str(RAW)},
        check=True,
    )
    sites, rows = [], []
    for name in [*(f"micro_{k}" for k in MICRO), *ADDED]:
        counts, choices = replay(binary, name + "__o0")
        sites.extend(counts)
        rows.extend(choices)
        all_sites = next(r for r in counts if r["consumer"] == "all")
        print(name, {k: all_sites[k] for k in ("offers", "multi", "distinct_pc")}, flush=True)
    online.write(OUT / "key_counts.csv", sites)
    online.write(OUT / "key_choices.csv", rows)
    online.write(OUT / "key_summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    main()
