"""Replay frozen integer policies on the original three validation partitions.

Run after retain_integer.py. No model, cutoff, memory or query changes.
"common" assumes the first proposal can arrive after 21 (translation hit)
or 51 (miss) cycles. "modeled" uses each integer scorer's uncontended
path-length dependent handoff and the same 30-cycle miss penalty. Both add
the original spacing * rank. "open" removes only the Gate A veto. It still
charges gate latency and MACs. Neither experiment models queue contention,
a changed demand stream, relay responses, bandwidth or IPC.

Credit counts timely proposal/target pairs, including duplicate proposals.
Unique counts distinct future residual demand IDs within each timing scenario.
The denominator cap21 and the paired score exactly follow retain_fit.best.
On macro rows counts are summed over workloads. Rates and score weight the
three workloads equally. All summary SDs are across matched training seeds.
"""
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from retain_fit import (OUT, TRAIN, SEEDS, INVALID, dataset, gate_model,
                        gate_input, installed, online, read, score, target, tokens)
from retain_integer import MODULES, delay, reload
from retain_memory import DELAYS

HIT, MISS = DELAYS
PENALTY = MISS-HIT
RATES = ("admit_pct", "proposals_per_lookup", "first_cycles", "score")


def metrics(ids, pick, timely, pos, case):
    paid = pick & timely
    # A demand can be paid by different queries. A later slot adds reach
    # only when no earlier top-ranked proposal paid that same demand.
    reached = np.unique(ids[paid])
    top = np.unique(ids[paid & (pos == 0)])
    return {case+"_credit": int(paid.sum()), case+"_unique": len(reached),
            case+"_beyond_first": len(reached)-len(top)}


def replay(row, x, which):
    seed, kind = int(row["seed"]), row["kind"]
    gate, dim, gate_cycles = gate_model(seed)
    model = reload(row)
    module = MODULES[kind]
    spacing = int(installed(seed, "b_only").read_text().split()[11])
    rank = module.scores(model, tokens(x))
    ids = x[:, :, 2]
    valid = ids != INVALID
    # Remain faithful to tie order and duplicate/current-line masks in best().
    # ID 0 is a real proposal with no observed subsequent use. It costs a slot.
    rank = np.where(valid, rank, -np.inf)
    order = np.argsort(-rank, axis=1, kind="stable")
    pos = np.argsort(order, axis=1)
    degree = int(row["degree"])
    eligible = valid & (rank >= float(row["rank_cut"])) & (pos < degree)
    granted = score(gate, gate_input(x, dim)) >= int(row["gate_cut"])
    model_cycles = delay(model, gate_cycles, x)
    work = [0]+[module.cost(kind, model.hidden, j)["macs"] for j in range(1, x.shape[1]+1)]
    rank_macs = np.asarray(work)[x[:, 0, 12].astype(int)]
    truth = target(x, HIT)
    rows = []
    for timing, cycles in (("common", np.full(len(x), HIT)), ("modeled", model_cycles)):
        due = cycles[:, None]+spacing*pos
        hit, miss = target(x, due), target(x, due+PENALTY)
        for mode, allow in (("deployed", granted), ("open", np.ones_like(granted))):
            use = eligible & allow[:, None]
            group = []
            for i, name in enumerate(TRAIN):
                keep = which == i
                queries = int(keep.sum())
                admits = int(allow[keep].sum())
                pick = use & keep[:, None]
                n = int(pick.sum())
                cap = len(np.unique(ids[truth & keep[:, None]]))
                r = dict(queries=queries, grants=admits, emitting=int(pick.any(1).sum()),
                         admit_pct=100*admits/queries, proposals=n, proposals_per_lookup=n/queries,
                         cap21=cap, first_cycles=float(cycles[keep].mean()),
                         gate_macs=queries*(dim+1)*len(gate[1]),
                         rank_macs=int(rank_macs[allow & keep].sum()),
                         **metrics(ids, pick, hit, pos, "hit"), **metrics(ids, pick, miss, pos, "miss"))
                r["score"] = (r["hit_unique"]+r["miss_unique"])/max(1, cap+n)
                assert r["miss_unique"] <= r["hit_unique"] <= n
                if timing == "modeled" and mode == "deployed":
                    for k, ref in (("hit_unique", "hit"), ("miss_unique", "miss"),
                                   ("proposals", "requests"), ("score", "score")):
                        assert np.isclose(r[k], float(row[name+"_"+ref]), rtol=1e-10, atol=1e-12)
                group.append(r)
            macro = {k: (mean if k in RATES else sum)(v[k] for v in group) for k in group[0]}
            if timing == "modeled" and mode == "deployed":
                assert macro["grants"] == int(row["grants"])
                assert np.isclose(macro["score"], float(row["calibration"]), rtol=1e-10, atol=1e-12)
            for name, r in zip((*TRAIN, "macro"), [*group, macro]):
                rows.append(dict(kind=kind, seed=seed, name=name, timing=timing, gate=mode,
                                 degree=degree, spacing=spacing, **r))
    return rows


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["kind"], r["name"], r["seed"])
        groups[key][r["timing"], r["gate"]] = r
    paired = defaultdict(list)
    for (kind, name, seed), scenarios in groups.items():
        base = scenarios["modeled", "deployed"]
        common = scenarios["common", "deployed"]
        opened = scenarios["modeled", "open"]
        assert len(scenarios) == 4
        assert base["proposals"] == common["proposals"]
        delta = {k: base[k] for k in base if k not in ("name", "kind", "seed", "timing", "gate")}
        # Positive timing differences reflect lost reach when charging the
        # model's own latency. Positive gate differences count work avoided
        # or additional distinct targets that opening Gate A would reach.
        for k in ("hit_unique", "miss_unique", "hit_credit", "miss_credit", "score"):
            delta["common_minus_modeled_"+k] = common[k]-base[k]
        for k in ("grants", "proposals", "rank_macs", "hit_unique", "miss_unique",
                  "hit_credit", "miss_credit", "score"):
            d = opened[k]-base[k]
            if k != "score":
                assert d >= 0
            delta["open_minus_deployed_"+k] = d
        paired[kind, name].append((seed, delta))
    out = []
    for (kind, name), samples in paired.items():
        assert sorted(s for s, _ in samples) == sorted(SEEDS)
        r = dict(kind=kind, name=name, fits=len(samples))
        for k in samples[0][1]:
            vals = [a[k] for _, a in samples]
            r[k] = mean(vals)
            if k in ("hit_unique", "miss_unique", "score", "proposals") or "_minus_" in k:
                r[k+"_sd"] = stdev(vals)
        out.append(r)
    return out


if __name__ == "__main__":
    val, which = dataset("val")
    models = read(OUT/"integer.csv")
    rows = [r for model in models for r in replay(model, val, which)]
    summary = summarize(rows)
    online.write(OUT/"timing_replay.csv", rows)
    online.write(OUT/"timing_effects.csv", summary)
    print(len(models), "frozen fits matched integer calibration", len(rows), "replay rows")
    for r in summary:
        if r["name"] == "macro":
            print(r["kind"], "unique hit/miss", round(r["hit_unique"], 1), round(r["miss_unique"], 1),
                  "common minus modeled", round(r["common_minus_modeled_hit_unique"], 1),
                  round(r["common_minus_modeled_miss_unique"], 1), "open minus deployed",
                  round(r["open_minus_deployed_proposals"], 1), "proposals",
                  round(r["open_minus_deployed_hit_unique"], 1), round(r["open_minus_deployed_miss_unique"], 1))
