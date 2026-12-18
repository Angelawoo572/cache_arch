"""Matched 2 x 2 test of Gate A and field selection, followed by 21 inputs.

Run after query_results.py with prefixes joint_four_ and joint_. Pass --four
to publish just the factorial table and figure while the wider run is ongoing.
All IPC ratios compare like-sized windows at the same fit. Fast has one
deterministic run per input. Its repeated references are never additional fits.
"""
import argparse
from statistics import geometric_mean, mean, stdev

import numpy as np
from matplotlib.patches import FancyBboxPatch

from query_plots import (BLUE, INK, JADE, LABELS, LIGHT, MUTE, PALE, RED, RULE,
                         header, plt, save)
from query_runs import OUT, SEEDS, online, read
from retain_plots import LABELS as PRIOR

FOUR = list(LABELS)
OTHERS = ["tree", "branch_test", "tree_confirm", "unseen_tree", "walk_small",
          "walk64", "walk_test", "walk128", "unseen_walk", "list", "cold_test",
          "hash", "bucket_test", "index1", "index2", "csr", "stride"]
LABEL = {**LABELS, **PRIOR, "index1": "Single index", "index2": "Double index"}
FACTORS = ("q_cross", "q_mlp", "q_unique", "q_joint")
CONTROLS = ("fast", "b_only", "old")


def matched(prefix, names, arms):
    records = read(OUT / (prefix + "live.csv"))
    index = {(r["name"], r["arm"], int(r["seed"])): r for r in records}
    expected = {(n, a, s) for n in names for a in (*CONTROLS, *arms)
                for s in ([0] if a == "fast" else SEEDS)}
    assert len(index) == len(records) and set(index) == expected
    for n in names:
        group = [r for r in records if r["name"] == n]
        for key in ("roi_insts", "original_misses", "load_commits", "nopf_cycles"):
            assert len({float(r[key]) for r in group}) == 1, (n, key)
    for arm in arms:
        for s in SEEDS:
            assert len({index[n, arm, s]["model_sha256"] for n in names}) == 1
    return index


def percent(a, b):
    return 100 * a / b if b else ""


def compare(index, group, names, arm, bases):
    """IPC and DRAM changes are geometric means of matched ratios.

    Fit SD is the sample SD of five geometric means, one per initialization.
    Outcome rates pool counters. Counts sum over inputs and average over fits.
    Queue depths and MSHR blocked cycles per KI average the individual windows.
    """
    points = [(n, s) for s in SEEDS for n in names]

    def get(n, a, s):
        return index[n, a, 0 if a == "fast" else s]

    rows = [get(n, arm, s) for n, s in points]
    fits = 1 if arm == "fast" else len(SEEDS)
    out = dict(group=group, arm=arm, inputs=len(names), fits=fits,
               runs=len({r["run"] for r in rows}), pairs=len(points))
    for base in bases:
        controls = [get(n, base, s) for n, s in points]
        ratios = [float(b["cycles"]) / float(r["cycles"]) for r, b in zip(rows, controls)]
        by_fit = [geometric_mean(ratios[i:i+len(names)])
                  for i in range(0, len(points), len(names))]
        out["ipc_vs_" + base + "_pct"] = 100 * (geometric_mean(by_fit) - 1)
        out["ipc_vs_" + base + "_sd_pp"] = 100 * stdev(by_fit)
        out["wins_" + base] = sum(x > 1 for x in ratios)
        out["ties_" + base] = sum(x == 1 for x in ratios)
        out["losses_" + base] = sum(x < 1 for x in ratios)
        out["net_vs_" + base] = sum(float(r["timely"]) - float(b["timely"])
                                    for r, b in zip(rows, controls)) / len(SEEDS)
        out["cycles_saved_vs_" + base] = sum(float(b["cycles"]) - float(r["cycles"])
                                             for r, b in zip(rows, controls)) / len(SEEDS)
        dram = [(float(r["dram_bytes_per_ki"]), float(b["dram_bytes_per_ki"]))
                for r, b in zip(rows, controls)]
        out["pooled_dram_vs_" + base + "_pct"] = 100 * (sum(v for v, _ in dram) / sum(u for _, u in dram) - 1) if sum(u for _, u in dram) else ""
        out["dram_vs_" + base + "_pct"] = (
            100 * (geometric_mean(v / u for v, u in dram) - 1)
            if all(v and u for v, u in dram) else "")

    nopf = [float(r["nopf_cycles"]) / float(r["cycles"]) for r in rows]
    out["ipc_vs_nopf_pct"] = 100 * (geometric_mean(nopf) - 1)
    out["wins_nopf"] = sum(x > 1 for x in nopf)
    out["ties_nopf"] = sum(x == 1 for x in nopf)
    out["losses_nopf"] = sum(x < 1 for x in nopf)

    def total(k):
        return sum(float(r.get(k) or 0) for r in rows)

    out.update(accuracy=percent(total("useful"), total("issued")),
               timeliness=percent(total("useful"), total("useful") + total("late_issues")),
               coverage=percent(total("timely"), total("original_misses")),
               macs_per_load=total("learned_macs") / total("load_commits"))
    for k in ("issued", "useful", "late_issues", "timely", "original_misses",
              "rob_pending", "learned_macs", "learned_mac_wait", "learned_mac_drops",
              "learned_query_busy", "learned_query_eligible", "learned_query_keys",
              "learned_query_scored", "learned_query_full", "learned_query_skip",
              "learned_query_gate_macs", "learned_query_field_macs",
              "learned_query_update_full", "issue_full", "jobs_full", "xlat_misses",
              "xlat_rejected", "xlat_faults"):
        out[k] = total(k) / len(SEEDS)
    for k in ("old_gained", "old_lost", "old_net", "gained_vs_fast", "lost_vs_fast"):
        if arm != "fast":
            out[k] = total(k) / len(SEEDS)
    if arm != "fast":
        assert out["old_net"] == out["net_vs_old"]
    for k in ("controller_avg_read_queue", "controller_avg_write_queue",
              "l1d_mshr_blocked_cycles_per_ki", "l2_mshr_blocked_cycles_per_ki",
              "l3_mshr_blocked_cycles_per_ki", "dram_bytes_per_ki"):
        vals = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
        out["mean_" + k] = mean(vals) if len(vals) == len(rows) else ""
    return out


def summarize(index, groups, arms):
    return {(group, arm): compare(index, group, names, arm, (*CONTROLS, *arms))
            for group, names in groups.items() for arm in (*CONTROLS, *arms)}


def signed(x):
    if x == 0:
        return "0"
    return (f"{x:+.2f}" if abs(x) >= 1 else f"{x:+.4f}").replace("-", "−")


def factorial(stats, four):
    fig = plt.figure(figsize=(14.5, 7.25))
    header(fig, "Does the field scorer change which gate works best?",
           "The four branching layouts use identical B models, address sources and queue capacities. Only Gate A and the field scorer vary.")
    fig.text(.045, .774, "IPC ratio to the previous temporal A", weight="bold", size=13)
    for i, label in enumerate(["Cross-attention", "Field MLP"]):
        fig.text(.207 + i*.161, .706, label, color=INK, size=11, weight="bold", ha="center")
    for i, (cross, mlp) in enumerate((FACTORS[:2], FACTORS[2:])):
        y = .552 - i*.232
        fig.text(.045, y, ["Original\ngate", "Revised\ngate"][i], color=[BLUE, JADE][i],
                 weight="bold", size=11, va="center", linespacing=1.5)
        for j, arm in enumerate((cross, mlp)):
            x = .207 + j*.161
            row = stats["four", arm]
            box = FancyBboxPatch((x-.071, y-.094), .142, .188, fc=[PALE, LIGHT][i], ec="none",
                                 transform=fig.transFigure, boxstyle="round,pad=.004,rounding_size=.012")
            fig.add_artist(box)
            gm = 1 + row["ipc_vs_old_pct"]/100
            fig.text(x, y+.008, f"{gm:.3f}×", size=21, color=INK, ha="center", weight="bold")
            fig.text(x, y-.045, f"Fit SD  {row['ipc_vs_old_sd_pp']:.2f} pp",
                     size=10, color=MUTE, ha="center")
    for i, (a, base) in enumerate((("q_unique", "q_cross"), ("q_joint", "q_mlp"))):
        value = stats["four", a]["ipc_vs_" + base + "_pct"]
        fig.text(.207+.161*i, .162, signed(value)+"%", weight="bold", ha="center",
                 color=RED if value < 0 else INK, size=11)
    fig.text(.045, .162, "Gate effect", color=MUTE, size=10)
    ax = fig.add_axes([.603, .225, .281, .446])
    fig.text(.506, .774, "Field MLP vs cross-attention with the same gate", weight="bold", size=13)
    fig.text(.506, .709, "●  Original gate", color=BLUE, weight="bold")
    fig.text(.613, .709, "●  Revised gate", color=JADE, weight="bold")
    fig.text(.903, .709, "IPC change", color=MUTE)
    ax.axvline(0, color=MUTE, lw=1)
    for i, (a, base) in enumerate((("q_mlp", "q_cross"), ("q_joint", "q_unique"))):
        color = (BLUE, JADE)[i]
        for j, n in enumerate(FOUR):
            points = [100 * (float(four[n, base, s]["cycles"]) /
                             float(four[n, a, s]["cycles"]) - 1) for s in SEEDS]
            m = stats[n, a]["ipc_vs_" + base + "_pct"]
            y = j+(i-.5)*.31
            ax.plot([min(points), max(points)], [y, y], lw=1.25, color=color, alpha=.55)
            ax.scatter(points, [y]*len(points), s=17, color=color, alpha=.5, zorder=3)
            ax.scatter(m, y, s=69, marker="D", edgecolor="white", color=color, zorder=4)
            ax.text(1.063, y, signed(m)+"%", transform=ax.get_yaxis_transform(),
                    va="center", size=9.6, color=color, weight="bold")
    ax.set_ylim(len(FOUR)-.55, -.55)
    ax.set_yticks(range(len(FOUR)), LABELS.values())
    ax.grid(axis="x", color=RULE, zorder=0)
    ax.set_xlabel("IPC change (%)")
    fig.text(.045, .088, "Gate effect compares the revised gate with the original at fixed scorer. Diamonds show geometric means. Dots show five individual training seeds.", color=MUTE)
    save(fig, "joint_factorial",
         "Each cell combines four inputs and five matched fits. Fit SD measures variation across the five per-fit geometric means in percentage points.")


def scope(stats):
    fig = plt.figure(figsize=(14.5, 10))
    header(fig, "Where does the revised Gate A with a field MLP help?",
           "Each row compares the same instruction window across five fits. Fast and B remain active. The two rightmost IPC columns isolate changes within A.")
    # A single zero-based scale shows overall benefit. Numeric columns retain tiny effects.
    ax = fig.add_axes([.04, .123, .902, .666])
    labels = [*FOUR, *OTHERS, "four", "other", "all"]
    names = {**LABEL, "four": "Four branching layouts", "other": "Other 17 inputs", "all": "All 21 inputs"}
    y = np.arange(len(labels), dtype=float)
    for k in [4, 8, 15, 17, 21]:
        y[k:] += .3
        ax.axhline(y[k]-.65, color=RULE, lw=.95)
    ax.axhspan(y[-3]-.64, y[-1]+.55, color=PALE, zorder=-1)
    ax.set_xlim(0, 1)
    ax.set_ylim(y[-1]+.55, -.55)
    ax.axis("off")
    values = [stats[n, "q_joint"]["ipc_vs_fast_pct"] for n in labels]
    scale = max(map(abs, values)) or 1
    zero = .231
    for x, t, anchor in [(.006, "Input", "left"), (zero, "IPC vs Fast", "left"),
                         (.569, "vs Fast", "right"), (.706, "vs previous A", "right"),
                         (.862, "vs original cross", "right"), (.991, "Key reads", "right")]:
        ax.text(x, 1.023, t, transform=ax.transAxes, size=10.5, ha=anchor, color=INK, weight="bold")
    ax.axvline(zero, color=MUTE, lw=.9)
    for v, h, key in zip(values, y, labels):
        row = stats[key, "q_joint"]
        weight = "bold" if key in ("four", "other", "all") else "normal"
        end = zero+.239*v/scale
        c = JADE if v > 0 else RED if v < 0 else MUTE
        ax.plot([zero, end], [h, h], lw=3.5, color=c, alpha=.78, solid_capstyle="round")
        ax.scatter(end, h, color=c, s=22, zorder=3)
        ax.text(.006, h, names[key], va="center", weight=weight)
        for x, b in zip([.569, .706, .862], ["fast", "old", "q_cross"]):
            val = row["ipc_vs_" + b + "_pct"]
            ax.text(x, h, signed(val)+"%", ha="right", va="center", weight=weight,
                    color=JADE if val > 0 else RED if val < 0 else MUTE)
        ax.text(.991, h, f"{row['learned_query_keys']:,.1f}", ha="right", va="center",
                weight=weight, color=INK)
    fig.text(.045, .071, "Previous A includes Fast, B and the older temporal MLP. Original cross uses the original lead gate and a single cross-attention head.", color=MUTE)
    save(fig, "joint_scope",
         "IPC changes use geometric means of matched ratios. Key reads count accepted future-key requests, summed over the inputs in each row and averaged over fits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four", action="store_true")
    args = parser.parse_args()
    four = matched("joint_four_", FOUR, FACTORS)
    groups = {n: [n] for n in FOUR}
    groups["four"] = FOUR
    stats = summarize(four, groups, FACTORS)
    online.write(OUT / "joint_four_pairs.csv", list(stats.values()))
    factorial(stats, four)
    if not args.four:
        wide = matched("joint_", FOUR + OTHERS, ("q_cross", "q_joint"))
        for k in wide.keys() & four.keys():
            assert wide[k]["run"] == four[k]["run"]
        groups = {n: [n] for n in OTHERS}
        groups.update(other=OTHERS, all=FOUR + OTHERS)
        stats.update(summarize(wide, groups, ("q_cross", "q_joint")))
        online.write(OUT / "joint_pairs.csv", list(stats.values()))
        scope(stats)
