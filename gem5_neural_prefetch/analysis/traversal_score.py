#!/usr/bin/env python3
"""Score matched gem5 M9 runs by committed-load ordinal. See measurement/traversal/scoring.md."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from np_join import OUTCOME_NAMES, Arm, aligned, fast_outcome
from np_measure import (CHEAPEST_NAMES, LONG_LATENCY, chain_depth, cheapest,
                        mechanism_classes, share)
from np_relations import fit, read_edges
from np_streams import Capture
from np_validate import read_stats

STUDY = Path(os.environ.get("GEM5_STUDY", Path(__file__).resolve().parents[1]))
ARM = re.compile(r"m9_(?P<start>[a-z0-9_]+)_d(?P<distance>\d+)_h(?P<depth>\d+)"
                 r"_w(?P<width>\d+)_b(?P<budget>\d+)")


def design(name):
    match = ARM.fullmatch(name)
    if match:
        return {k: v if k == "start" else int(v) for k, v in match.groupdict().items()}
    if name.startswith("m9_"):
        raise ValueError(f"unknown M9 arm syntax: {name}")
    return {"start": name, "budget": 0}


def check_budgets(arms, fast):
    if fast != "fast" and not (ARM.fullmatch(fast) and design(fast)["start"] == "fast"):
        raise ValueError(f"--fast requires a fast-only reference, got {fast}")
    for arm in arms:
        if arm.startswith("m9_") and design(arm)["budget"] != design(fast)["budget"]:
            raise ValueError(f"{arm} needs a fast-only arm at the same budget as the candidate")


def roi_stats(run):
    """One core and one memory channel. Never substitute controller requests for DRAM."""
    stats = read_stats(run)

    def one(suffix):
        values = [val for key, val in stats.items() if key == suffix or key.endswith("." + suffix)]
        if len(values) > 1:
            raise ValueError(f"{run}: ambiguous gem5 statistic {suffix}")
        if values and math.isfinite(float(values[0])):
            return float(values[0])
        return None

    out = {"stats_instructions": one("simInsts"),
           "dram_read_bursts": one("dram.readBursts"),
           "dram_write_bursts": one("dram.writeBursts"),
           "dram_read_bytes": one("dramBytesRead"),
           "dram_write_bytes": one("dramBytesWritten"),
           "controller_read_requests": one("readReqs"),
           "controller_write_requests": one("writeReqs"),
           "controller_avg_read_queue": one("avgRdQLen"),
           "controller_avg_write_queue": one("avgWrQLen"),
           "controller_read_retries": one("numRdRetry"),
           "controller_write_retries": one("numWrRetry")}
    r, w = out["dram_read_bytes"], out["dram_write_bytes"]
    out["dram_bytes"] = r + w if r is not None and w is not None else None
    for level in ("l1d", "l2", "l3"):
        path = f"cache_hierarchy.{level}."
        out[level + "_mshr_blocked_cycles"] = one(path + "blockedCycles::no_mshrs")
        if level != "l3":
            for count in ("pfIssued", "pfUseful", "pfUnused", "pfHitInMSHR"):
                out[f"{level}_{count}"] = one(path + "prefetcher." + count)
    for key in ("rdAccesses", "rdMisses", "wrAccesses", "wrMisses"):
        out["dtb_" + key] = one("dtb." + key)
    extra = run / "m5out" / "m9.json"
    out["has_m9_counters"] = extra.exists()
    if extra.exists():
        for k, v in json.loads(extra.read_text()).items():
            if isinstance(v, (list, dict)) or (isinstance(v, float) and not math.isfinite(v)):
                raise ValueError(f"{extra}: expected finite scalar or null for {k}")
            out["m9." + k] = v
    return out


def outcomes(arm):
    """M1 excludes L2 first uses. Preserve it and score the inclusive definition too."""
    legacy = fast_outcome(arm, 2)
    inclusive = legacy.copy()
    # Late merges and split loads which missed again keep their original outcome.
    inclusive[(legacy == 3) & arm.pf_hit[2]] = 0
    return inclusive, legacy


class Snapshot:
    """Release S4/S6 matrices before reading the next arm, including their views."""

    def __init__(self, run, name):
        a = Arm(run)
        self.info, self.counts, self.n = a.info, a.counts, a.n
        work = self.counts["instructions_at_finish"] - self.counts["instructions_before_window"]
        if (self.info["arm"] != name or self.n != self.counts["committed_loads"]
                or work != self.info["measured_instructions"] or work <= 0
                or self.counts["instructions_before_window"] != self.info["warmup_instructions"]
                or a.window_cycles() <= 0):
            raise ValueError(f"{run}: incomplete capture or inconsistent run_info")
        for stream in ("load_time", "cache"):
            rows = a.capture.stream(stream).rows
            if rows != self.counts["rows"][stream]:
                raise ValueError(f"{run}: {stream} length mismatch")
        self.name, self.run, self.period = name, run, a.period
        self.paddr, self.stall = a.paddr.copy(), a.stall
        self.t_issue, self.t_data, self.latency = a.t_issue, a.t_data, a.latency
        self.miss1, self.original = a.miss[1], a.miss[2]
        self.outcome, self.legacy = outcomes(a)
        self.cycles, self.ipc = a.window_cycles(), work / a.window_cycles()
        self.stats = roi_stats(run)
        if self.stats.get("m9.roi_insts", work) != work:
            raise ValueError(f"{run}: M9 counters do not span the captured window")

    def verify(self, nopf):
        for field in ("binary", "args", "checkpoint", "measured_instructions",
                      "warmup_instructions", "clock_period_ticks", "caches", "o3_sizes"):
            if self.info[field] != nopf.info[field]:
                raise ValueError(f"{self.run}: incomparable {field}")
        if not aligned(self, nopf) or not self.hash_ok(nopf, "v1_address_hash", missing=True):
            raise ValueError(f"{self.run}: V1 failed, committed loads differ")

    def hash_ok(self, other, key, missing=None):
        if key not in self.counts or key not in other.counts:
            return missing
        return self.counts[key] == other.counts[key]


def residual(y):
    return (y == 1) | (y == 2)


def changes(original, ref, new):
    """Two distinct denominators: all original misses and residuals of the reference."""
    out = {name: int(np.count_nonzero(original & (new == i)))
           for i, name in enumerate(OUTCOME_NAMES)}
    count = int(np.count_nonzero(original))
    before, after = ref == 0, new == 0
    gained = int(np.count_nonzero(original & ~before & after))
    lost = int(np.count_nonzero(original & before & ~after))
    res = original & residual(ref)
    covered = int(np.count_nonzero(res & after))
    out.update(original_misses=count, gained=gained, lost=lost, net=gained - lost,
               reference_residual=int(res.sum()), gained_from_residual=covered,
               gained_from_other=gained - covered, residual_now=out["late"] + out["miss"],
               residual_persistent=int(np.count_nonzero(res & residual(new))),
               residual_new=int(np.count_nonzero(original & ~res & residual(new))),
               residual_coverage=share(covered, res.sum()))
    for name in ("gained", "lost", "net", "timely", "late"):
        out[name + "_share"] = share(out[name], count)
    out["late_share_of_prefetch_uses"] = share(out["late"], out["late"] + out["timely"])
    return out


def summary(ident, nopf, ref, arm):
    original = nopf.original
    now = original & residual(arm.outcome)
    metrics = changes(original, ref.outcome, arm.outcome)
    legacy = changes(original, ref.legacy, arm.legacy)
    matched = design(arm.name)["budget"] == design(ref.name)["budget"]
    out = {**ident, **design(arm.name), "same_budget": matched if arm.name != "nopf" else None,
           "instructions": arm.info["measured_instructions"],
           "loads": arm.n, "uops": arm.counts["committed_uops"],
           "same_address_hash": arm.hash_ok(nopf, "v1_address_hash"),
           "same_value_hash": arm.hash_ok(nopf, "load_value_hash"),
           "cycles": arm.cycles, "ipc": arm.ipc, "cycles_saved_vs_fast": ref.cycles - arm.cycles,
           "ipc_ratio_vs_fast": arm.ipc / ref.ipc, "ipc_ratio_vs_nopf": arm.ipc / nopf.ipc,
           "all_load_stall_cycles": float(arm.stall.sum()),
           "residual_stall_cycles": float(arm.stall[now].sum()),
           "residual_stall_share": float(arm.stall[now].sum()) / arm.cycles,
           **metrics, **{"legacy_" + k: v for k, v in legacy.items()}, **arm.stats}
    for key in ("dram_read_bursts", "dram_read_bytes", "dram_bytes"):
        x, y = arm.stats[key], ref.stats[key]
        out[key + "_ratio_vs_fast"] = share(x, y) if x is not None else None
    return out


def labels(nopf, ref, out, slicer):
    """Fit each no-prefetch dependence graph once. Freeze deep-chain labels on fast."""
    folder = nopf.run / "capture"
    load = Capture(folder).table("load")
    path = folder / "edges.u64le"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if not path.exists():
            path = Path(tmp) / "edges.u64le"
            subprocess.run([str(slicer), str(folder), str(path)], check=True)
        edges = read_edges(path)
    if (len(load["pc"]) != nopf.n or len(edges) != nopf.n or
            not np.array_equal(edges[:, 0], np.arange(nopf.n))):
        raise ValueError(f"{folder}: dependence slice misaligned")
    rel = fit(load, edges)
    del edges
    groups = mechanism_classes(load, rel, nopf.miss1)
    depth = chain_depth(rel, ref.latency >= LONG_LATENCY)
    group = cheapest(groups, depth)
    derived = rel["derived"]
    source = rel["origin"]
    page = load["vaddr"] >> np.uint64(12)
    reasons = {
        "value_any": derived,
        "value_cross_pc": derived & (load["pc"] != load["pc"][rel["producer"]]),
        "value_origin_cross_pc": derived & (load["pc"] != load["pc"][source]),
        "value_other_page": derived & (page != page[source]),
        "value_bit_vector": derived & (rel["shift"] < 0),
        "no_exact_value": ~derived,
    }
    # M5 relation IDs already encode both PCs, shift, base and uop depth.
    # Give unmatched sites a separate namespace, grouped by consumer PC.
    idx = np.flatnonzero(nopf.original)
    key = rel["relation"][idx].copy()
    missing = key < 0
    key[missing] = -1 - np.unique(load["pc"][idx[missing]], return_inverse=True)[1].reshape(-1)
    _, first, site = np.unique(key, return_index=True, return_inverse=True)
    sample = idx[first]
    table = []
    for i in sample:
        entry = dict(consumer_pc=hex(int(load["pc"][i])))
        if derived[i]:
            entry.update(producer_pc=hex(int(load["pc"][rel["producer"][i]])),
                         shift=int(rel["shift"][i]), base=hex(int(rel["base"][i])),
                         uop_depth=int(rel["depth"][i]))
        table.append(entry)
    sites = (idx, site.reshape(-1), table, groups["delta"][idx], groups["known_page"][idx])
    return (group, reasons, source), sites


def mechanisms(ident, labels_, nopf, ref, arm):
    """One disjoint partition plus explicitly overlapping diagnostic slices."""
    group, reasons, source = labels_
    rows = []
    for kind, names in (("partition", CHEAPEST_NAMES), ("overlap", reasons)):
        for i, name in enumerate(names):
            original = nopf.original & ((group == i) if kind == "partition" else reasons[name])
            before = original & residual(ref.outcome)
            now = original & residual(arm.outcome)
            row = {**ident, "kind": kind, "mechanism": name,
                   **changes(original, ref.outcome, arm.outcome),
                   "reference_residual_stall": float(ref.stall[before].sum()),
                   "residual_stall": float(arm.stall[now].sum()),
                   "now_late_stall": float(arm.stall[now & (arm.outcome == 1)].sum()),
                   "now_miss_stall": float(arm.stall[now & (arm.outcome == 2)].sum())}
            idx = np.flatnonzero(now & (source >= 0))
            origin_data = arm.t_data[source[idx]]
            observed = (origin_data > 0) & (arm.t_issue[idx] >= 0) & (arm.t_data[idx] > 0)
            idx = idx[observed]
            slack = (arm.t_issue[idx] - origin_data[observed]) / arm.period
            row.update(value_targets_with_timing=len(idx),
                       median_value_slack=float(np.median(slack)) if len(idx) else None,
                       stall_slack_below_latency=float(arm.stall[idx][slack < arm.latency[idx]].sum()))
            rows.append(row)
    return rows


def residual_sites(ident, lab, ref, arm, observed):
    """Top residuals by current stall. Group identities are frozen before scoring."""
    (_, reasons, source), (idx, site, table, delta, known) = lab
    before, now = ref.outcome[idx], arm.outcome[idx]
    pending = residual(now)
    if not pending.any():
        return []
    stall = arm.stall[idx]

    def group_sum(mask, weighted=False):
        weight = stall[mask] if weighted else None
        return np.bincount(site[mask], weights=weight, minlength=len(table))

    weight = group_sum(pending, True)
    by_stall = np.argsort(-weight, kind="stable")
    counts = group_sum(pending)
    persistent = group_sum(pending & residual(before))
    lost = group_sum(pending & (before == 0))
    late = group_sum(now == 1)
    cross_page = group_sum(pending & reasons["value_other_page"][idx])
    step = group_sum(pending & delta)
    recent = group_sum(pending & known)
    root = source[idx]
    returned = arm.t_data[root]
    timed = pending & (root >= 0) & (returned > 0) & (arm.t_issue[idx] >= 0) & (arm.t_data[idx] > 0)
    slack = (arm.t_issue[idx] - returned) / arm.period
    with_time = group_sum(timed)
    short = group_sum(timed & (slack < arm.latency[idx]), True)
    total = weight.sum()
    rows = []
    for k in by_stall[counts[by_stall] > 0][:16]:
        detected = None
        if "producer_pc" in table[k] and observed is not None:
            key = (int(table[k]["producer_pc"], 16), int(table[k]["consumer_pc"], 16),
                   table[k]["shift"], int(table[k]["base"], 16))
            detected = key in observed
        rows.append({**ident, "rank": len(rows) + 1, **table[k], "detected": detected,
                     "residual_stall": weight[k], "share_of_residual_stall": share(weight[k], total),
                     "residual_now": counts[k], "residual_persistent": persistent[k],
                     "residual_new": counts[k] - persistent[k], "lost_to_residual": lost[k],
                     "late": late[k],
                     "miss": counts[k] - late[k], "same_pc_delta": step[k],
                     "known_page": recent[k], "value_other_page": cross_page[k],
                     "value_targets_with_timing": with_time[k],
                     "stall_slack_below_latency": short[k]})
    return rows


def relation_rows(ident, arm, top):
    """M5 top list is curated by stall and omits width. Outside it does not mean false."""
    path = arm.run / "m5out" / "m9_relations.csv"
    if not path.exists():
        return {"has_relation_log": False}, [], None
    observed = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"producer", "consumer", "shift", "base", "bytes"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: invalid relation columns")
        for x in reader:
            key = (int(x["producer"]), int(x["consumer"]), int(x["shift"]), int(x["base"]) % 2**64)
            observed.setdefault(key, set()).add(int(x["bytes"]))
    rows, matches = [], set()
    for r in top:
        key = tuple(int(r[k], 0) for k in ("producer_pc", "consumer_pc", "shift", "base"))
        if key in observed:
            matches.add(key)
        rows.append({**ident, "m5_rank": r["rank"], "m5_stall_share": float(r["stall_share"]),
                     "producer_pc": r["producer_pc"], "consumer_pc": r["consumer_pc"],
                     "shift": r["shift"], "base": r["base"], "detected": key in observed,
                     "observed_widths": "|".join(map(str, sorted(observed.get(key, ()))))})
    return {"has_relation_log": True, "distinct_online_relation_keys": len(observed),
            "m5_top_keys_matched": len(matches) if rows else None,
            "m5_top_stall_share_matched": sum(r["m5_stall_share"] for r in rows if r["detected"])
            if rows else None}, rows, observed


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def score_window(args, workload, offset, top, arms):
    window = f"{workload}__o{offset}"

    def read(name):
        return Snapshot(args.runs / f"{window}__{name}", name)

    nopf, ref = read("nopf"), read(args.fast)
    ref.verify(nopf)
    expected = (500_000, 2_000_000) if workload.startswith("micro_") else (5_000_000, 20_000_000)
    if (nopf.info["warmup_instructions"], nopf.info["measured_instructions"]) != expected:
        raise ValueError(f"{window}: incorrect fixed-work window, expected {expected}")
    lab = None if args.skip_mechanisms else labels(nopf, ref, args.out, args.slicer)
    windows, slices, relations, sites = [], [], [], []
    for name in dict.fromkeys(["nopf", args.fast] + arms):
        print(f"{window} {name}", flush=True)
        arm = nopf if name == "nopf" else ref if name == args.fast else read(name)
        arm.verify(nopf)
        arm.verify(ref)
        ident = dict(workload=workload, offset=offset, arm=name, reference=args.fast)
        counts, matches, observed = relation_rows(ident, arm, top)
        windows.append({**summary(ident, nopf, ref, arm), **counts})
        relations.extend(matches)
        if lab is not None:
            slices.extend(mechanisms(ident, lab[0], nopf, ref, arm))
            sites.extend(residual_sites(ident, lab, ref, arm, observed))
        del arm
    # Hindsight envelope among the controls supplied for this window, explicitly
    # distinct from a deployable policy or an equal-traffic experiment.
    controls = [row for row in windows if row["same_budget"]
                and row["start"] in ("fast", "stride", "bop", "ampm")]
    best = max(controls, key=lambda row: row["ipc"])
    for row in windows:
        row["matched_controls"] = "|".join(x["arm"] for x in controls)
        row["best_matched_control"] = best["arm"]
        row["ipc_ratio_vs_best_matched"] = row["ipc"] / best["ipc"] if row["same_budget"] else None
    return windows, slices, relations, sites


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=STUDY / "raw/m9/pcid_v1/runs")
    parser.add_argument("--slicer", type=Path, default=STUDY / "raw/tools/np_slice")
    parser.add_argument("--arms", required=True, help="comma-separated names, including controls if desired")
    parser.add_argument("--fast", default="fast", help="matched-budget fast-only arm")
    parser.add_argument("--only", default="", help="prefix of workload__oOFFSET")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this comparison")
    parser.add_argument("--skip-mechanisms", action="store_true")
    args = parser.parse_args(argv)
    arms = [x.strip() for x in args.arms.split(",")]
    if not all(re.fullmatch(r"[a-z0-9_]+", name) for name in [*arms, args.fast]):
        parser.error("invalid arm name")
    check_budgets(arms, args.fast)
    spec = json.loads((STUDY / "sim/workloads.json").read_text())
    selected = [(w, offset) for w, info in spec.items() for offset in info["offsets"]
                if f"{w}__o{offset}".startswith(args.only)]
    if not selected:
        parser.error("no registered windows matched --only")
    with (STUDY / "measurement/tables/m5_top_relations.csv").open(newline="") as f:
        m5 = [row for row in csv.DictReader(f) if row["arm"] == "fast"]
    for w, offset in selected:
        for name in ["nopf", args.fast, *arms]:
            run = args.runs / f"{w}__o{offset}__{name}"
            for file in ("capture/capture_counts.json", "m5out/run_info.json", "m5out/stats.txt"):
                if not (run / file).is_file():
                    raise FileNotFoundError(run / file)
    args.out.mkdir(parents=True, exist_ok=False)
    tables = ([], [], [], [])
    for w, offset in selected:
        top = [r for r in m5 if r["workload"] == w and int(r["offset"]) == offset]
        for table, batch in zip(tables, score_window(args, w, offset, top, arms)):
            table.extend(batch)
    for name, rows in zip(("windows", "mechanisms", "relations", "sites"), tables):
        write_csv(args.out / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
