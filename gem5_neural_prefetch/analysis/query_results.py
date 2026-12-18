"""Audit the committed load stream before comparing each query model with its own fit.

    python -B analysis/query_results.py --names key_train2 key_train4 --arms q_cross --seeds 811
    python -B analysis/query_results.py --arms q_cross
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import geometric_mean, mean, stdev

import numpy as np
from np_streams import Capture
from query_runs import (CONTROLS, OUT, ROOT, SEEDS, captured, installed, one, online,
                        options, previous, prior, read, setup)
from retain_results import checked, load, report, service

SPREAD = ("ipc_vs_b_pct", "ipc_vs_old_pct", "ipc_vs_fast_pct", "ipc_vs_nopf_pct",
          "old_net", "net", "net_vs_fast", "dram_vs_b_pct", "dram_vs_old_pct",
          "learned_local_sent", "cycles_saved", "cycles_vs_old", "pending_vs_old",
          "accuracy", "timeliness", "coverage")
EXTRA = ("inflight present duplicates xlat_faults probe_busy expired dtb_rdAccesses "
         "dtb_rdMisses controller_read_retries controller_avg_write_queue "
         "l1d_mshr_blocked_cycles_per_ki dram_read_bytes dram_write_bytes "
         "learned_macs learned_memo_hits learned_relay_queries learned_relay_grants "
         "learned_relay_proposals learned_relay_continued learned_relay_miss_drops "
         "learned_relay_full learned_relay_merged learned_path_considered "
         "learned_path_retained learned_path_updates learned_busy learned_max_mac_queue").split()


def verify_config(row, arm, seed):
    job = json.loads((ROOT / row["run"] / "complete.json").read_text())
    args = job["args"]
    cfg = Path(args[args.index("--neural-config") + 1])
    digest = online.digest(cfg)
    assert job["sha256"][str(cfg)] == digest
    lines = cfg.read_text().splitlines()
    assert lines[0] == installed(seed, "b_only").read_text().strip()
    if arm == "b_only":
        assert len(lines) == 1
    else:
        original = previous(seed).read_text().splitlines()
        if arm != "old":
            plan = OUT / "plans" / str(seed) / (arm + ".txt")
            original.append(plan.read_text().strip())
        assert original == lines
    row["model_sha256"] = digest


def verify_reference(name, ref):
    window = "micro_" + name + "__o0"
    counts = Capture(ROOT / "raw/runs" / (window + "__nopf") / "capture").counts
    cycles = (counts["finish_tick"] - counts["enable_tick"]) / ref.period
    # Archived inputs share the same capture format as the newly added forks.
    files = (OUT / (name + "_input.csv"), prior.OUT / (name + "_input.csv"),
             prior.OUT / "inputs.csv", prior.FIELD / "inputs.csv", prior.FIELD / "confirm_input.csv",
             prior.OUT.parent / "paths/fresh_inputs.csv", prior.OUT.parent / "temporal/inputs.csv")
    spec, = [r for f in files if f.is_file() for r in read(f) if r["name"] == name]
    assert spec["same_values"] == "1" and spec["window"] == window
    assert counts["v1_address_hash"] == spec["v1_address_hash"]
    assert counts["load_value_hash"] == spec["nopf_value_hash"] == spec["fast_value_hash"]
    assert len(ref.pc) == int(spec["loads"]) and int(ref.miss.sum()) == int(spec["original_misses"])
    assert cycles == float(spec["nopf_cycles"])
    for arm in ("fast", "b_only"):
        assert float(captured(name)[arm]["cycles"]) == float(spec[arm + "_cycles"])
    return cycles


def change(row, base):
    x = "dram_bytes_per_ki"
    return 100 * (row[x] / base[x] - 1) if base[x] else ""


def common(row, status, fast, nopf_cycles, misses):
    control, before, _ = fast
    gained = int((misses & (before != 0) & (status == 0)).sum())
    lost = int((misses & (before == 0) & (status != 0)).sum())
    result = dict(ipc_vs_fast_pct=100 * (control["cycles"] / row["cycles"] - 1),
                  ipc_vs_nopf_pct=100 * (nopf_cycles / row["cycles"] - 1),
                  nopf_cycles=nopf_cycles, fast_cycles=control["cycles"],
                  dram_vs_fast_pct=change(row, control), gained_vs_fast=gained,
                  lost_vs_fast=lost, net_vs_fast=gained - lost)
    for k in EXTRA:
        result[k] = row.get(k, 0 if k.startswith("learned_") else "")
    result.update((k, v) for k, v in row.items() if k.startswith("learned_query_"))
    return result


def case(name, opt):
    ref = load("micro_" + name + "__o0")
    cycles = verify_reference(name, ref)
    identity = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))

    def evaluate(arm, seed):
        row = one((name, arm, seed), summary=True, fresh=opt.fresh_controls)
        if arm != "fast":
            verify_config(row, arm, seed)
        t, p = checked(row, ref, identity)
        return row, t, p

    fast = evaluate("fast", 0)
    f, ft, fp = fast
    record = report(f, f, ft, ft, ref.miss, fp, fp)
    record.update(common(f, ft, fast, cycles, ref.miss))
    # The fixed Fast reference has no trained seed or paired B comparison.
    for k in ("ipc_vs_b_pct", "dram_vs_b_pct", "cycles_saved", "pending_saved",
              "gained", "lost", "net", "gained_b_pending", "gained_new_pending",
              "lost_b_pending", "lost_new_pending"):
        record[k] = ""
    rows = [record]
    for seed in opt.seeds:
        b, bt, bp = evaluate("b_only", seed)
        old, ot, op = evaluate("old", seed)
        if seed == SEEDS[0]:
            assert b["cycles"] == float(captured(name)["b_only"]["cycles"])
            # The training residual mask used exactly these three executions.
            trace = np.memmap(prior.ROOT / "raw/brain/temporal" / name / "trace.bin",
                              "<u8", "r").reshape(-1, 10)
            assert np.array_equal(identity, trace[:, :2])
            assert np.array_equal(ref.miss & np.isin(ft, (1, 2)) & (bt != 0), trace[:, 7])
        residual = ref.miss & np.isin(ft, (1, 2)) & (bt != 0)
        uncovered = residual & (ot != 0)
        bs, valid = service(b)
        for arm in dict.fromkeys((*CONTROLS, *opt.arms)):
            if arm == "old":
                r, t, p = old, ot, op
            elif arm == "b_only":
                r, t, p = b, bt, bp
            else:
                r, t, p = evaluate(arm, seed)
            result = report(r, b, t, bt, ref.miss, p, bp)
            result.update(common(r, t, fast, cycles, ref.miss))
            gained = ref.miss & (ot != 0) & (t == 0)
            lost = ref.miss & (ot == 0) & (t != 0)
            svc, good = (bs, valid) if arm == "b_only" else service(r)
            still = residual & valid & good & np.isin(bt, (1, 2)) & np.isin(t, (1, 2))
            saved = residual & (t == 0)
            result.update(
                arm=arm, ipc_vs_old_pct=100 * (old["cycles"] / r["cycles"] - 1),
                cycles_vs_old=old["cycles"] - r["cycles"],
                pending_vs_old=int(op.sum()) - int(p.sum()),
                dram_vs_old_pct=change(r, old),
                old_gained=int(gained.sum()), old_lost=int(lost.sum()),
                old_net=int(gained.sum()) - int(lost.sum()),
                fast_b_residual=int(residual.sum()), residual_timely=int(saved.sum()),
                residual_pending_saved=int(bp[residual].sum()) - int(p[residual].sum()),
                rescued_pending_saved=int(bp[saved].sum()) - int(p[saved].sum()),
                still_pending_saved=int(bp[still].sum()) - int(p[still].sum()),
                residual_still_gap=int(still.sum()), still_earlier=int((still & (svc < bs)).sum()),
                still_later=int((still & (svc > bs)).sum()),
                still_service_saved=int((bs[still] - svc[still]).sum()),
                fast_b_old_residual=int(uncovered.sum()),
                new_residual_timely=int((uncovered & (t == 0)).sum()))
            assert result["old_net"] == result["timely"] - int((ref.miss & (ot == 0)).sum())
            assert result["net_vs_fast"] == result["timely"] - record["timely"]
            rows.append(result)
    print(name, len(rows), "runs checked", flush=True)
    return rows


def effects(rows, opt):
    for name in opt.names:
        for arm in dict.fromkeys(("fast", *CONTROLS, *opt.arms)):
            fits = [x for x in rows if x["name"] == name and x["arm"] == arm]
            assert [r["seed"] for r in fits] == ([0] if arm == "fast" else opt.seeds)
            d = dict(name=name, arm=arm, runs=len(fits))
            if arm != "fast":
                d["wins_old"] = sum(r["cycles_vs_old"] > 0 for r in fits)
                d["losses_old"] = sum(r["cycles_vs_old"] < 0 for r in fits)
            for k in fits[0]:
                if k in ("name", "arm", "seed", "run", "window", "model_sha256"):
                    continue
                values = [r[k] for r in fits if r[k] is not None and r[k] != ""]
                d[k] = mean(values) if values else ""
                if k in SPREAD:
                    d[k + "_sd"] = stdev(values) if len(values) > 1 else ""
            yield d


def groups(rows, opt):
    for arm in dict.fromkeys((*CONTROLS, *opt.arms)):
        data = [r for r in rows if r["arm"] == arm]
        by_pair = {(r["name"], r["seed"]): r for r in data}
        assert len(by_pair) == len(data) == len(opt.names) * len(opt.seeds)
        d = dict(arm=arm, inputs=len(opt.names), fits=len(opt.seeds))
        for metric in ("ipc_vs_b_pct", "ipc_vs_old_pct", "ipc_vs_fast_pct", "ipc_vs_nopf_pct"):
            by_seed = [geometric_mean(1 + by_pair[n, s][metric] / 100 for n in opt.names)
                       for s in opt.seeds]
            d[metric] = 100 * (geometric_mean(by_seed) - 1)
            d[metric + "_seed_sd"] = 100 * stdev(by_seed) if len(by_seed) > 1 else ""
        for k in ("net", "old_net", "net_vs_fast", "issued", "useful", "late_issues",
                  "original_misses", "timely"):
            d[k] = sum(r[k] for r in data) / len(opt.seeds)
        d["accuracy"] = 100 * d["useful"] / d["issued"] if d["issued"] else ""
        first = d["useful"] + d["late_issues"]
        d["timeliness"] = 100 * d["useful"] / first if first else ""
        d["coverage"] = 100 * d["timely"] / d["original_misses"] if d["original_misses"] else ""
        d["macs_per_load"] = sum(r["learned_macs"] for r in data) / sum(r["load_commits"] for r in data)
        for k in ("dram_vs_old_pct", "dram_vs_b_pct"):
            values = [r[k] for r in data if r[k] != ""]
            d["mean_" + k] = mean(values) if values else ""
        yield d


def summarize(opt):
    with ThreadPoolExecutor(opt.jobs) as pool:
        rows = [r for batch in pool.map(lambda n: case(n, opt), opt.names) for r in batch]
    counters = sorted({k for r in rows for k in r if k.startswith("learned_query_")})
    for row in rows:
        for counter in counters:
            row.setdefault(counter, 0)
    for filename, data in (("live", rows), ("effects", list(effects(rows, opt))),
                           ("groups", list(groups(rows, opt)))):
        online.write(OUT / (opt.prefix + filename + ".csv"), data)


if __name__ == "__main__":
    setup()
    summarize(options(__doc__, mode="summarize"))
