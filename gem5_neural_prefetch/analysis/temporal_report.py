"""Recreate figures from the published tables without simulator logs."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "measurement/brain/temporal"
FAMILIES = ("mlp", "cnn", "attention1", "attention2")
METHODS = ("MLP", "1D CNN", "1 head", "2 heads")
ARMS = ("timing", "pending")
WORK = {"list": "Original list", "walk_test": "96K list", "hash": "Original hash",
        "bucket_test": "Deeper hash", "tree": "Tree", "csr": "CSR gather",
        "stride": "Stride", "walk_small": "24K list*"}
NAVY, GRAY, BLUE, ORANGE = "#142B46", "#516577", "#136990", "#C55427"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": NAVY,
                     "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def read(table):
    with (OUT / (table+".csv")).open() as f:
        return list(csv.DictReader(f))


def emit(table, rows):
    with (OUT / (table+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize_ranks():
    configs, trials = read("rank_selected"), read("rank_transfer")
    result = []
    for arm in ARMS:
        for f in FAMILIES:
            conf = [r for r in configs if (r["family"], r["arm"]) == (f, arm)]
            seeds = sorted({r["seed"] for r in conf})
            assert len(conf) == len(seeds) == 5
            for mode in ("equal", "charged"):
                rows = [r for r in trials if (r["family"], r["arm"], r["mode"]) == (f, arm, mode)
                        and r["name"] != "walk_small"]
                by_seed = [[r for r in rows if r["seed"] == s] for s in seeds]
                assert all(len(g)==7 for g in by_seed)
                item = dict(arm=arm, family=f, mode=mode, h=int(conf[0]["h"]),
                            macs=int(conf[0]["macs"]), image_bytes=int(conf[0]["bytes"]),
                            cycles=rows[0]["cycles"], early_f1=mean(float(r["f1"]) for r in conf))
                for k in ("available", "grants", "proposed", "distinct", "pending",
                          "top1", "eligible", "fixed_count", "fixed_distinct", "fixed_pending"):
                    vals = [sum(int(r[k]) for r in g) for g in by_seed]
                    item[k], item[k+"_sd"] = mean(vals), stdev(vals)
                item["precision"] = 100*item["distinct"]/item["proposed"]
                item["first_correct_pct"] = 100*item["top1"]/item["eligible"]
                result.append(item)
    for arm in ARMS:
        assert len({r["fixed_count"] for r in result if r["arm"]==arm}) == 1
    emit("families", result)
    return result


def chart_ranks(rows):
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.15))
    fig.subplots_adjust(left=.11, right=.98, top=.72, bottom=.26, wspace=.32)
    fig.text(.033, .916, "Which network should choose a successor?", fontsize=18, weight="bold")
    fig.text(.034, .85, "Distinct timely targets in trace replay  /  Same gate and two choices per eligible history hit",
             color=GRAY, fontsize=11)
    for j, arm in enumerate(ARMS):
        a = ax[j]
        group = [r for r in rows if r["arm"]==arm]
        scale = max(r["fixed_distinct"]+r["fixed_distinct_sd"] for r in group)
        for i, mode in enumerate(("equal", "charged")):
            points = [r for r in group if r["mode"]==mode]
            x = np.array([r["fixed_distinct"] for r in points])
            sd = [r["fixed_distinct_sd"] for r in points]
            y = np.arange(4) + (i-.5)*.32
            hue = BLUE if not i else ORANGE
            a.barh(y, x, .29, color=hue, zorder=2,
                   label="Equal delay (28 cycles)" if not i else "Architecture delay")
            a.errorbar(x, y, xerr=sd, fmt="none", capsize=2, lw=1, color=NAVY)
            for xi, yi, err in zip(x, y, sd):
                a.text(xi+err+.02*scale, yi, f"{xi:.1f}", va="center", fontsize=9)
        a.set_title(["Timeliness training", "ROB-weighted training"][j], pad=11)
        a.set_yticks(range(4), METHODS)
        a.set_xlim(0, scale*1.24)
        a.tick_params(length=0)
        a.invert_yaxis()
        a.grid(axis="x", color="#DBE3EC", zorder=0)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.026, .082),
               frameon=False, ncol=2)
    fig.text(.034, .05, "Seven held-out inputs pooled per fit. Bars show the five-fit mean and sample SD. The 24K diagnostic is separate.",
             fontsize=9.5, color=GRAY)
    fig.savefig(OUT / "rank.png", dpi=145)
    plt.close(fig)


def effects():
    data = read("live")
    inputs = {r["name"]:r for r in read("inputs")}
    assert len(data) == len(WORK)*15
    assert len({(r["arm"], r["seed"], r["name"]) for r in data}) == len(data)
    results = []
    for name in WORK:
        fast = float(inputs[name]["fast_cycles"])
        for arm in ("b_only", *ARMS):
            rows = [r for r in data if (r["name"], r["arm"]) == (name, arm)]
            assert len(rows) == 5
            item = dict(name=name, arm=arm, ipc_vs_fast_pct=mean(
                100*(fast/float(r["cycles"])-1) for r in rows))
            for key in ("ipc_vs_b_pct", "dram_vs_b_pct", "cycles_saved", "pending_saved",
                        "macs_per_load", "gained", "lost", "net", "accuracy", "timeliness",
                        "coverage", "learned_jump_hits", "learned_jump_grants",
                        "learned_jump_proposed", "learned_local_sent", "learned_use_local",
                        "learned_jump_read_conflicts", "learned_jump_write_drops"):
                vals = [float(r[key]) for r in rows if r[key] != ""]
                item[key] = mean(vals) if vals else ""
                item[key+"_sd"] = stdev(vals) if len(vals) > 1 else ""
            item["wins"] = sum(float(r["cycles_saved"])>0 for r in rows)
            item["ties"] = sum(float(r["cycles_saved"])==0 for r in rows)
            results.append(item)
    emit("effects", results)
    return results


def compare_compact():
    """Paired changes relative to the eight-unit pending ranker at fixed gate."""
    full = {(r["name"], r["seed"]): r for r in read("live") if r["arm"] == "pending"}
    checks = read("compact")
    small = {(r["name"], r["seed"]): r for r in checks if r["arm"] == "compact"}
    assert len(small) == 15
    for r in checks:
        if r["arm"] == "b_only":
            p = full[r["name"], r["seed"]]
            assert float(p["cycles"])+float(p["cycles_saved"]) == float(r["cycles"])
    summary = []
    for name in sorted({n for n, s in small}):
        pairs = [(full[k], q) for k, q in small.items() if k[0] == name]
        assert len(pairs) == 5
        deltas = [100*(float(p["cycles"])/float(q["cycles"])-1) for p,q in pairs]
        item = dict(name=name, ipc_vs_pending_pct=mean(deltas), sd_pp=stdev(deltas),
                    wins=sum(x>0 for x in deltas), ties=sum(x==0 for x in deltas))
        for i, arm in enumerate(("pending", "compact")):
            for key in ("ipc_vs_b_pct", "dram_vs_b_pct", "pending_saved", "net", "learned_local_sent",
                        "learned_jump_grants", "learned_mac_a", "macs_per_load"):
                values = [float(pair[i][key]) for pair in pairs if pair[i][key] != ""]
                # A resident working set can have zero reference DRAM bytes.
                item[arm+"_"+key] = mean(values) if values else ""
        summary.append(item)
    emit("compact_summary", summary)


def chart_live(results):
    fig, (l, r) = plt.subplots(1, 2, figsize=(11.5, 6), gridspec_kw={"width_ratios":[1, 1.44]})
    fig.subplots_adjust(top=.75, bottom=.21, left=.14, right=.96, wspace=.37)
    fig.text(.033,.915,"What can temporal A add to Fast + B?", fontsize=18, weight="bold")
    fig.text(.034,.85,"Each simulation uses 500K warm-up and 2M measured instructions. All inputs use the same settings.",
             fontsize=10.5, color=GRAY)
    caps = {v["name"]: v for v in read("capacity")}
    l.set_title("Reachable loads in replay", pad=15)
    l.set_yticks(range(8), WORK.values())
    l.set_xlim(0, 1)
    l.set_xticks([])
    for j, (k, label) in enumerate((("ideal_distinct","Full history"),("bounded_distinct","256 entries"))):
        l.text(.48+j*.49, -.54, label, ha="right", color=GRAY, fontsize=9)
        for i, key in enumerate(WORK):
            l.text(.48+j*.49, i, f"{int(caps[key][k]):,}", ha="right", va="center",
                   color=NAVY if j==0 else BLUE, weight="normal" if j==0 else "bold")
    r.set_title("IPC change vs Fast + B in gem5", pad=15)
    for j, arm in enumerate(ARMS):
        pts = [z for z in results if z["arm"]==arm]
        x = np.array([z["ipc_vs_b_pct"] for z in pts])
        sd = np.array([z["ipc_vs_b_pct_sd"] for z in pts])
        y = np.arange(8) + (j-.5)*.33
        hue = (BLUE, ORANGE)[j]
        r.errorbar(x, y, xerr=sd, fmt="o", color=hue, capsize=3,
                   label=("Timeliness", "ROB-weighted")[j], markersize=6)
        for xi, yi, e in zip(x, y, sd):
            r.text(xi+e+.027, yi, f"{xi:+.3f}%" if xi else "0", fontsize=9, va="center")
    for a in (l,r):
        a.set_ylim(7.6,-.99)
        a.tick_params(length=0)
        for y in range(0,8,2):
            a.axhspan(y-.46, y+.46, color="#EFF4F8", zorder=-1)
        a.axhline(6.5, color="#93A8BC", ls="--", lw=1)
    r.set_yticks([])
    r.axvline(0, lw=1, color=GRAY, zorder=-1)
    r.margins(x=.15)
    r.set_xlim(right=max(1.18,r.get_xlim()[1]+.1))
    r.xaxis.set_major_formatter(lambda x, pos: f"{x:g}%")
    r.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.025,-.245))
    fig.text(.034,.062,"* The 24K list is a follow-up capacity diagnostic. Points show means with sample SD over five fits.",
             fontsize=9.5, color=GRAY)
    fig.savefig(OUT / "live.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks-only", action="store_true")
    opts = p.parse_args()
    chart_ranks(summarize_ranks())
    if not opts.ranks_only:
        chart_live(effects())
        compare_compact()
