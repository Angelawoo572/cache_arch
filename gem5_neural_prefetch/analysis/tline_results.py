"""Pair the full temporal extension with the previous full system, Fast and NoPF.

Rows in live.csv are individual gem5 runs. Windows and groups give every
input equal weight for IPC. Rates pool events, counts sum over the inputs
and then average over fits. A fit always shares its seed with the old plan.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import geometric_mean, mean, stdev
from types import SimpleNamespace

import numpy as np

from compact_extra_results import controls
from compact_live import online, read
from query_results import verify_reference
from temporal_live import checked, report
from tline_live import ROOT, OUT, SEEDS, TEST, FOCUS, MODELS, setup, run, selected
from transfer_links import load


COMPACT = OUT.parent / "compact"
TIMELINE = ("lookups hits busy drops updates grants proposed macs wait old miss writes write_drops conflicts").split()
PRESSURE = ("issue_full jobs_full xlat_hits xlat_misses xlat_faults xlat_rejected "
            "dtb_rdAccesses dtb_rdMisses").split()
QUEUES = ("controller_avg_read_queue", "controller_avg_write_queue")
BLOCKED = [level + "_mshr_blocked_cycles" for level in ("l1d", "l2", "l3")]


def archive():
    plans = {int(r["seed"]): r["sha256"] for r in read(COMPACT / "plans.csv")
             if r["arm"] == "winner"}
    records = read(COMPACT / "live.csv") + read(OUT.parent / "compact_extra/live.csv")
    prior = {(r["name"], int(r["seed"])): r for r in records}
    assert len(prior) == len(records) == len(TEST) * len(SEEDS)
    assert set(prior) == {(n, s) for n in TEST for s in SEEDS}
    for (n, s), row in prior.items():
        assert row["arm"] == "winner" and row["model_sha256"] == plans[s], (n, s)
    index = {r["input"]: r for r in read(COMPACT / "ipc.csv") if r["set"] != "training only"}
    assert set(index) == set(TEST)
    return index, prior


def load_run(path):
    folder = ROOT / path
    job = json.loads((folder / "complete.json").read_text())
    return online.read_run(job, folder), job


def verify_pair(old, before, new):
    path = ROOT / new["run"] / "complete.json"
    after = json.loads(path.read_text())
    assert online.digest(ROOT / old["run"] / "complete.json") == old["manifest"]

    def profile(job):
        args = job["args"].copy()
        config = Path(args.pop(args.index("--neural-config") + 1))
        stamps = {k: v for k, v in job["inputs"].items() if k != job["gem5"]}
        return config, args, stamps

    for key in ("window", "mode", "warmup", "measure", "hold", "outcomes", "rob_and_fills"):
        assert before[key] == after[key], key
    base, args, stamps = profile(before)
    cfg, other, restored = profile(after)
    assert args == other and stamps == restored
    for job, plan, row in ((before, base, old), (after, cfg, new)):
        assert job["sha256"][str(plan)] == row["model_sha256"] == online.digest(plan)
    lines = base.read_text().splitlines()
    extended = cfg.read_text().splitlines()
    assert len(extended) > len(lines) and extended[:len(lines)] == lines
    # Keep every existing weight file and its bytes, including the B gate.
    for k, v in before["sha256"].items():
        if k.endswith(".txt") and k != str(base):
            assert after["sha256"][k] == v, k
    for k, v in after["sha256"].items():
        assert online.digest(Path(k)) == v, k
    return online.digest(path)


def reference(old):
    if old["suite"] != "A study":
        c, ident, miss, fast, ft, fp = controls(old["window"])
        assert c["same_values"] == int(old["same_values"])
        return SimpleNamespace(period=c["period"]), ident, miss, fast, ft, fp, c["nopf_cycles"]
    ref = load(old["window"])
    ident = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    fast, _ = load_run(old["fast_run"])
    ft, fp = checked(fast, ref, ident)
    assert int(old["same_values"]) == 1
    return ref, ident, ref.miss, fast, ft, fp, verify_reference(old["name"], ref)


def metrics(row, stats, prefix):
    for key in ("cycles", "ipc", "rob_pending", "stats_instructions", "dram_bytes",
                "dram_bytes_per_ki", *PRESSURE, *QUEUES, *BLOCKED):
        row[prefix + key] = stats[key]
    for key in BLOCKED:
        row[prefix + key + "_per_ki"] = stats[key + "_per_ki"]
    for name, key in (("issued", "issued"), ("useful", "used"), ("late_issues", "late")):
        row[prefix + name] = sum(stats[key + "_" + unit] for unit in ("stride", "spp", "btu"))
    row[prefix + "learned_macs"] = stats.get("learned_macs", 0)


def matched(name, meta, prior, kinds, runner=run):
    ref, ident, miss, fast, ft, fp, nopf = reference(prior[name, SEEDS[0]])
    result = []
    for seed in SEEDS:
        old = prior[name, seed]
        before, spec = load_run(old["run"])
        assert old["window"] == fast["window"] == before["window"] == meta["window"]
        assert int(old["same_values"]) == int(meta["control_values_match"])
        assert before["cycles"] == float(old["cycles"]) and before["arm"] == old["arm"]
        assert old["fast_run"] == fast["run"] and float(old["fast_cycles"]) == fast["cycles"]
        assert nopf == float(old["nopf_cycles"])
        bt, bp = checked(before, ref, ident)
        for kind in kinds:
            now = runner(name, seed, kind, summary=True)
            assert (now["name"], now["seed"], now["arm"]) == (name, seed, kind)
            stamp = verify_pair(old, spec, now)
            nt, npending = checked(now, ref, ident)
            row = report(now, before, nt, bt, miss, npending, bp)
            row["ipc_vs_prior_pct"] = row.pop("ipc_vs_b_pct")
            row["dram_vs_prior_pct"] = row.pop("dram_vs_b_pct")
            for k in ("gained", "lost"):
                row[k + "_prior_pending"] = row.pop(k + "_b_pending")
            for k in ("original_misses", "roi_insts", "load_commits"):
                assert row[k] == int(old[k]), k
            assert row["reference_timely"] == int(old["timely"])
            metrics(row, now, "")
            metrics(row, fast, "fast_")
            metrics(row, before, "prior_")
            saved = bp.astype(np.int64) - npending
            assert int(saved.sum()) == row["pending_saved"]
            # Exposed ROB waits and elapsed CPU cycles have separate denominators.
            row["neither_pending_saved"] = int(saved[miss & (bt != 0) & (nt != 0)].sum())
            gains = np.count_nonzero(miss & (ft != 0) & (nt == 0))
            losses = np.count_nonzero(miss & (ft == 0) & (nt != 0))
            timely = np.count_nonzero(miss & (ft == 0))
            assert row["timely"] - timely == gains - losses and timely == int(old["fast_timely"])
            row.update(suite=old["suite"], family=meta["family"], description=meta["description"],
                       same_values=int(old["same_values"]), manifest=stamp, prior_manifest=old["manifest"],
                       prior_run=old["run"], prior_model_sha256=old["model_sha256"],
                       fast_run=fast["run"], fast_manifest=online.digest(ROOT / fast["run"] / "complete.json"),
                       nopf_cycles=nopf, nopf_ipc=now["roi_insts"] / nopf,
                       ipc_vs_fast_pct=100 * (fast["cycles"] / now["cycles"] - 1),
                       ipc_vs_nopf_pct=100 * (nopf / now["cycles"] - 1),
                       fast_gained=gains, fast_lost=losses, fast_net=gains - losses,
                       fast_timely=timely, prior_timely=row["reference_timely"],
                       fast_cycles_saved=fast["cycles"] - now["cycles"],
                       fast_pending_saved=fast["rob_pending"] - now["rob_pending"])
            for k in TIMELINE:
                row["tl_" + k] = now.get("learned_tl_" + k, 0)
            assert row["tl_lookups"] == row["tl_hits"] + row["tl_miss"]
            deferred = now.get("learned_tl_deferred", 0)
            if runner is not run:
                row["tl_deferred"] = deferred
            assert row["tl_hits"] == deferred + row["tl_busy"] + row["tl_drops"] + row["tl_updates"]
            assert row["tl_old"] <= row["tl_updates"] and row["tl_proposed"] <= row["tl_grants"]
            assert row["tl_macs"] <= row["learned_mac_a"]
            assert row["learned_macs"] == sum(row["learned_mac_" + k] for k in ("a", "b", "indicator"))
            result.append(row)
    if "mlp" in kinds:
        mlp = {r["seed"]: r["cycles"] for r in result if r["arm"] == "mlp"}
        for r in result:
            r["mlp_cycles"] = mlp[r["seed"]]
            r["ipc_vs_mlp_pct"] = 100 * (r["mlp_cycles"] / r["cycles"] - 1)
    print(name, len(result), "matched", flush=True)
    return result


def ratio(a, b, scale=1):
    return scale * a / b if b else ""


def aggregate(group, rows):
    names = {r["name"] for r in rows}
    kind, = {r["arm"] for r in rows}
    assert len(rows) == len(names) * len(SEEDS)
    assert {(r["name"], r["seed"]) for r in rows} == {(n, s) for n in names for s in SEEDS}
    out = dict(group=group, arm=kind, inputs=len(names), runs=len(rows),
               unequal_controls=len({r["name"] for r in rows if not r["same_values"]}))

    def total(k):
        return sum(r[k] for r in rows)

    for base in ("prior", "fast", "nopf", "mlp"):
        key = base + "_cycles"
        if key not in rows[0]:
            continue
        paired = [(r[key] / r["cycles"], r) for r in rows]
        fits = [geometric_mean(q for q, r in paired if r["seed"] == s) for s in SEEDS]
        inputs = [geometric_mean(q for q, r in paired if r["name"] == n) for n in names]
        out["ipc_vs_" + base + "_pct"] = 100 * (geometric_mean(fits) - 1)
        out["sd_vs_" + base + "_pp"] = 100 * stdev(fits)
        for suffix, values in (("runs", [q for q, _ in paired]), ("inputs", inputs)):
            out[suffix + "_faster_" + base] = sum(v > 1 for v in values)
            out[suffix + "_same_" + base] = sum(v == 1 for v in values)
            out[suffix + "_slower_" + base] = sum(v < 1 for v in values)

    out["nopf_ipc"] = geometric_mean(r["nopf_ipc"] for r in rows)
    for p in ("", "prior_", "fast_"):
        out[p + "ipc"] = geometric_mean(r[p + "ipc"] for r in rows)
        useful = total(p + "useful")
        out[p + "accuracy"] = ratio(useful, total(p + "issued"), 100)
        out[p + "timeliness"] = ratio(useful, useful + total(p + "late_issues"), 100)
        out[p + "coverage"] = ratio(total(p + "timely"), total("original_misses"), 100)
        out[p + "macs_per_load"] = ratio(total(p + "learned_macs"), total("load_commits"))
        for k in ("issued", "useful", "late_issues", "timely", "rob_pending", "learned_macs", *PRESSURE):
            out[p + k] = total(p + k) / len(SEEDS)
        for k in (*BLOCKED, "dram_bytes"):
            out[p + k + "_per_ki"] = ratio(total(p + k), total(p + "stats_instructions"), 1000)
        for k in QUEUES:
            out[p + k] = mean(r[p + k] for r in rows)
        if p:
            rate = out[p + "dram_bytes_per_ki"]
            out["dram_vs_" + p + "pct"] = ratio(out["dram_bytes_per_ki"] - rate, rate, 100)
    out["fast_vs_nopf_pct"] = 100 * (out["fast_ipc"] / out["nopf_ipc"] - 1)
    out["prior_vs_fast_pct"] = 100 * (out["prior_ipc"] / out["fast_ipc"] - 1)
    for k in ("load_commits original_misses gained lost net cycles_saved pending_saved "
              "gained_prior_pending gained_new_pending lost_prior_pending lost_new_pending "
              "neither_pending_saved fast_gained fast_lost fast_net fast_cycles_saved fast_pending_saved "
              "learned_mac_wait learned_mac_drops learned_mac_indicator learned_mac_a learned_mac_b "
              "learned_roots_sent learned_children_sent learned_jump_grants learned_jump_proposed").split():
        out[k] = total(k) / len(SEEDS)
    for k in TIMELINE:
        out["tl_" + k] = total("tl_" + k) / len(SEEDS)
    if "tl_deferred" in rows[0]:
        out["tl_deferred"] = total("tl_deferred") / len(SEEDS)
    out["tl_hit_pct"] = ratio(total("tl_hits"), total("tl_lookups"), 100)
    out["tl_updates_pct"] = ratio(total("tl_updates"), total("tl_hits"), 100)
    out["tl_old_pct"] = ratio(total("tl_old"), total("tl_updates"), 100)
    out["tl_wait_per_update"] = ratio(total("tl_wait"), total("tl_updates"))
    out["tl_macs_per_update"] = ratio(total("tl_macs"), total("tl_updates"))
    out["tl_macs_per_load"] = ratio(total("tl_macs"), total("load_commits"))
    out["tl_proposals_per_kl"] = ratio(total("tl_proposed"), total("load_commits"), 1000)
    return out


def summarize(mode, rows, index, names, kinds):
    assert len({r["run"] for r in rows}) == len(rows) == len(names) * len(kinds) * len(SEEDS)
    windows, groups = [], []
    for kind in kinds:
        batch = [r for r in rows if r["arm"] == kind]
        for s in SEEDS:
            assert len({r["model_sha256"] for r in batch if r["seed"] == s}) == 1
        for n in names:
            data = [r for r in batch if r["name"] == n]
            item = aggregate(n, data)
            for k in ("window", "name", "family", "description", "suite", "same_values", "roi_insts"):
                item[k] = data[0][k]
            for r in data:
                item["ipc_seed_" + str(r["seed"])] = r["ipc"]
            windows.append(item)
        sets = {"all": batch}
        for family in dict.fromkeys(index[n]["family"] for n in names):
            sets[family] = [r for r in batch if r["family"] == family]
        sets["outside_branching"] = [r for r in batch if r["family"] != "Branching"]
        if mode != "focus":
            sets["focus"] = [r for r in batch if r["name"] in FOCUS]
            sets["outside_focus"] = [r for r in batch if r["name"] not in FOCUS]
            sets["additional_14"] = [r for r in batch if r["suite"] != "A study"]
            sets["equal_control_values"] = [r for r in batch if r["same_values"]]
            sets["excluding_development_tree"] = [r for r in batch if r["name"] != "tree"]
        groups.extend(aggregate(label, data) for label, data in sets.items())
    trained = read(OUT / "selected.csv")
    for k in kinds:
        choices = [p for p in trained if p["kind"] == k]
        assert sorted(int(p["seed"]) for p in choices) == sorted(SEEDS)
        # Once a shape is selected, only the weights, cutoff and degree may differ by fit.
        shape, = {tuple(int(p[key]) for key in ("macs", "cycles", "image_bytes", "state_bytes",
                                                 "scratch_bytes")) for p in choices}
        macs, cycles, image, state, scratch = shape
        for r in rows:
            if r["arm"] == k:
                assert r["tl_macs"] == r["tl_updates"] * macs
        for r in windows + groups:
            if r["arm"] == k:
                r.update(network_bytes=image + state + scratch, model_macs=macs,
                         model_cycles=cycles, first_proposal_min_cycles=cycles + 4)
    for table, data in (("live", rows), ("windows", windows), ("summary", groups)):
        online.write(OUT / f"{mode}_{table}.csv", data)
    for r in groups:
        if r["group"] == "all":
            print(r["arm"], r["runs"], "runs", "  ".join(
                f"{k} {r['ipc_vs_' + k + '_pct']:+.4f}%" for k in ("prior", "fast", "nopf")))


def main(mode, jobs):
    setup()
    index, prior = archive()
    names = FOCUS if mode == "focus" else tuple(index)
    kinds = MODELS if mode == "focus" else (selected(),)
    runner = run
    if mode == "priority":
        from tline_priority import read_priority
        runner = read_priority
    with ThreadPoolExecutor(jobs) as pool:
        batches = pool.map(lambda n: matched(n, index[n], prior, kinds, runner), names)
        rows = [row for batch in batches for row in batch]
    summarize(mode, rows, index, names, kinds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("focus", "transfer", "priority"))
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    main(args.mode, args.jobs)
