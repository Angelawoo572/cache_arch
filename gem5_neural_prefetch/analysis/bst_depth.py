"""Locate BST gains by observed search depth on matched load streams.

The depth is counted after the run from Fast's verified links. No depth or
source from this file is available to a live run. Depth zero is the root.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from bst_results import (nodes, load, checked, recover, run, choices, setup, read,
                         TREES, SEEDS, OUT, QUERY, online)
from bst_plots import plt, header, save, BLUE, JADE, MUTE, RULE, INK


def profile(name, index):
    a, _ = nodes(name)
    pos = a["index"]
    root = a["root"]
    depth = a["depth"].astype(int)
    assert np.all(np.diff(pos.astype(int)) > 0)
    assert np.array_equal(depth, np.arange(len(pos)) - a["first"].astype(int))
    ref = load("micro_" + name + "__o0")
    ident = np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    cfg = choices()["cmp_all"]
    miss = ref.miss[pos]
    rows = []
    for seed in SEEDS:
        base = recover(index[name, seed])
        cur = run(name, seed, "cmp_all", cfg, summary=True)
        t, p = checked(base, ref, ident)
        u, q = checked(cur, ref, ident)
        before = miss & (t[pos] == 0)
        after = miss & (u[pos] == 0)
        wait = p[pos].astype(np.int64)
        saved = wait - q[pos].astype(np.int64)
        counters = dict(pivots=np.ones(len(pos), dtype=int), misses=miss,
                        before=before, after=after, gained=after & ~before,
                        lost=before & ~after, net=after.astype(int) - before,
                        wait=wait, pending_saved=saved)
        by_depth = {k: np.bincount(depth, weights=x) for k, x in counters.items()}
        for d in range(int(depth.max())+1):
            rows.append(dict(name=name, seed=seed, depth=d, searches=len(root),
                             **{k: int(x[d]) for k, x in by_depth.items()}))
    return rows


def summarize(rows, names):
    group = [r for r in rows if r["name"] in names]
    fields = ("pivots misses before after gained lost net wait pending_saved").split()
    out = []
    for d in range(1 + max(r["depth"] for r in group)):
        part = [r for r in group if r["depth"] == d]
        out.append(dict(depth=d, **{k: sum(r[k] for r in part) / len(SEEDS) for k in fields}))
    return out


def draw(rows):
    fig = plt.figure(figsize=(14.3, 7.4))
    header(fig, "Which levels of the search tree benefit?",
           "Three trees excluded from model selection. Each group contains pivot loads at one depth. The root is at depth zero.")
    d = np.arange(len(rows))
    for i, (full, change, title, units) in enumerate([
            ("misses", "net", "Pivot loads", "loads"),
            ("wait", "pending_saved", "ROB-head wait", "k cycles")]):
        for j, key in enumerate((full, change)):
            ax = fig.add_axes([.112+.479*i, .522-.292*j, .347, .195])
            if not j:
                ax.set_title(title, color=INK, pad=16)
            v = np.array([r[key] for r in rows]) / (1000 if i else 1)
            label = ("NoPF misses" if not i else "Wait before") if not j else (
                "Net timely gains" if not i else "Wait saved")
            color = BLUE if not j else JADE
            ax.plot(d, v, lw=2, color=color)
            ax.fill_between(d, 0, v, color=color, alpha=.09)
            ax.set_ylabel(units, color=MUTE)
            ax.text(.008, .91, label, transform=ax.transAxes, weight="bold", color=color, va="top")
            idx = int(np.argmax(v))
            ax.set_ylim(min(0, 1.15*np.min(v)), 1.20*np.max(v))
            ax.set_xlim(0, len(d) - 1)
            ax.scatter(idx, v[idx], s=38, color=color, zorder=5)
            ax.text(idx+1.6, v[idx], f"Depth {idx}", color=color, va="center", fontsize=10.5)
            if j:
                ax.set_xlabel("Depth in verified links")
            else:
                ax.set_xticklabels([])
            ax.axhline(0, lw=.8, color=MUTE)
            ax.grid(axis="y", color=RULE)
    peak = max(rows, key=lambda r: r["net"])
    peak_wait = max(rows, key=lambda r: r["wait"])
    fig.text(.045, .105, f"Net timely gains peaked at depth {peak['depth']}. The largest total wait before the extension was at depth {peak_wait['depth']}.",
             fontsize=12.5, color=INK, weight="bold")
    save(fig, "depth", "The two rows have different vertical scales. Depth comes from verified Fast comparisons. Counts sum three inputs and average five fits.")


if __name__ == "__main__":
    setup()
    archive = {(r["name"], int(r["seed"])): r for r in read(QUERY/"joint_live.csv")
               if r["arm"] == "q_joint"}
    with ThreadPoolExecutor(4) as pool:
        raw = [r for batch in pool.map(lambda n: profile(n, archive), TREES) for r in batch]
    for n in TREES:
        per = [r for r in raw if r["name"] == n]
        target = next(r for r in read(OUT/"results.csv") if r["group"] == n
                      and r["arm"] == "cmp_all")
        expected = float(target["register_net"]) + float(target["memory_net"])
        assert abs(sum(r["net"] for r in per) / len(SEEDS) - expected) < 1e-6
    result = summarize(raw, TREES[1:])
    online.write(OUT/"depth_live.csv", raw)
    online.write(OUT/"depth.csv", result)
    draw(result)
