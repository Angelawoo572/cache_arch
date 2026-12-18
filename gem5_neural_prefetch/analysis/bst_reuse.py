"""How often was this key itself seen before? Group measured pivot effects.

These history labels describe the committed trace. They never enter gem5.
A previous search in the bucket is a possible reuse, not a cache-hit claim.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bst_results import (nodes, load, checked, recover, run, choices, setup, read,
                         TREES, SEEDS, OUT, QUERY, online)


def history(name, index):
    a, _ = nodes(name)
    pos = a["index"]
    roots = a["root"]
    qid = a["qid"].astype(int) - 1
    cfg = choices()["cmp_all"]
    shift = 64 - (cfg[0].bit_length() - 1)
    sources = np.where(a["memory"][roots], "load", "register")
    last, seen = {}, set()
    labels = []
    age = np.zeros(len(roots), dtype=int)
    gap = np.zeros(len(roots), dtype=int)
    cross = np.zeros(len(roots), dtype=bool)
    for j, i in enumerate(roots):
        key = int(a["key"][i])
        tag = (int(a["epoch"][i]), (key ^ int(a["flip"][i])) >> shift)
        if tag in last:
            k = last[tag]
            gap[j] = j - k
            age[j] = int(pos[i]) - int(pos[roots[k]])
            cross[j] = sources[j] != sources[k]
            assert age[j] > 0
        labels.append("key_seen" if key in seen else
                      "new_key_old_bucket" if tag in last else "new_key_new_bucket")
        last[tag] = j
        seen.add(key)
    ref = load("micro_" + name + "__o0")
    ident = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    gains, losses, saved = [], [], []
    for seed in SEEDS:
        base = recover(index[name, seed])
        cur = run(name, seed, "cmp_all", cfg, summary=True)
        t, p = checked(base, ref, ident)
        u, q = checked(cur, ref, ident)
        before = t[pos] == 0
        after = u[pos] == 0
        for target, values in ((gains, ref.miss[pos] & after & ~before),
                               (losses, ref.miss[pos] & before & ~after),
                               (saved, p[pos].astype(np.int64) - q[pos].astype(np.int64))):
            target.append(np.bincount(qid, weights=values, minlength=len(roots)))
    return dict(name=np.repeat(name, len(roots)), source=sources, kind=np.array(labels),
                load_distance=age, query_distance=gap, other_source=cross,
                gains=np.mean(gains, axis=0), losses=np.mean(losses, axis=0),
                saved=np.mean(saved, axis=0))


def groups(data):
    for names, name in [*(([n], n) for n in TREES), (TREES[1:], "held_out"), (TREES, "all")]:
        for src in ("register", "load", "both"):
            mask = np.isin(data["name"], names)
            if src != "both":
                mask &= data["source"] == src
            for k in ("new_key_new_bucket", "new_key_old_bucket", "key_seen", "total"):
                subset = mask if k == "total" else mask & (data["kind"] == k)
                match = subset & (data["load_distance"] > 0)

                def total(field):
                    return round(float(data[field][subset].sum()), 3)

                def quantile(key, pct):
                    return float(np.percentile(data[key][match], pct)) if match.any() else ""

                yield dict(group=name, source=src, history=k, queries=int(subset.sum()),
                           earlier_bucket=int(match.sum()), different_source=int(total("other_source")),
                           median_loads=quantile("load_distance", 50),
                           p90_loads=quantile("load_distance", 90),
                           median_queries=quantile("query_distance", 50),
                           gained=total("gains"), lost=total("losses"),
                           net=round(total("gains") - total("losses"), 3),
                           pivot_pending_saved=total("saved"))


if __name__ == "__main__":
    setup()
    archive = {(r["name"], int(r["seed"])): r for r in read(QUERY / "joint_live.csv")
               if r["arm"] == "q_joint"}
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(lambda n: history(n, archive), TREES))
    combined = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    rows = list(groups(combined))
    for name in TREES:
        ref = next(r for r in read(OUT / "results.csv") if r["group"] == name
                   and r["arm"] == "cmp_all")
        for src, field in (("register", "register_net"), ("load", "memory_net")):
            tmp = [row for row in rows if row["group"] == name and row["source"] == src]
            assert abs(sum(r["net"] for r in tmp[:-1]) - float(ref[field])) < 1e-6
            assert sum(r["queries"] for r in tmp[:-1]) == tmp[-1]["queries"]
    online.write(OUT / "reuse.csv", rows)
