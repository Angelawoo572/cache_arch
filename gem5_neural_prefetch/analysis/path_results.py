"""Paired estimates, fixed-budget ranking and the delayed-result audit."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from online_runs import write

OUT = Path(__file__).resolve().parents[1]/"measurement/brain/paths"
ARMS = {"path_time": "Timing", "path_rob": "ROB-weighted"}
WALKS = {"walk_small": "24,576", "walk64": "65,536", "walk_test": "98,304", "walk128": "131,072"}
NAMES = {**{k: "List  "+v for k, v in WALKS.items()}, "bucket_test": "Deeper hash",
         "tree": "Tree", "hash": "Original hash", "list": "First traversal",
         "csr": "CSR gather", "stride": "Stride"}
KINDS = {"mlp": "MLP", "cnn": "1D CNN", "resnet": "Residual", "rnn": "RNN",
         "gru": "GRU", "lstm": "LSTM", "attention1": "1 head", "attention2": "2 heads"}
INK, MUTE, RULE = "#18334B", "#4B6578", "#DCE5E9"
JADE, RED, BLUE = "#067D73", "#B64A21", "#2956A2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": RULE, "text.color": INK, "xtick.color": MUTE,
                     "ytick.color": INK, "axes.labelcolor": MUTE, "ytick.major.size": 0,
                     "xtick.major.size": 0, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 14, "axes.titlesize": 12})


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def header(fig, title, caption):
    fig.text(.045, .931, title, size=20, weight="bold")
    fig.text(.045, .875, caption, size=11, color=MUTE)


def save(fig, stem, note):
    fig.text(.045, .04, note, size=9.7, color=MUTE)
    fig.savefig(OUT/(stem+".png"), dpi=155, facecolor="white")
    plt.close(fig)


def encoder_table():
    rows = read("encoder_test.csv")
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == 5 and len(rows) == len(ARMS)*len(KINDS)*len(NAMES)*len(seeds)
    ans = []
    for arm, kind in product(ARMS, KINDS):
        group = [r for r in rows if (r["arm"], r["kind"]) == (arm, kind)]
        result = dict(arm=arm, kind=kind)
        for key in "h steps lr first macs parameters state_bytes image_bytes".split():
            result[key], = {r[key] for r in group}
        for key in "fixed_count equal_two charged_two sends distinct pending".split():
            totals = []
            for seed in seeds:
                sub = [r for r in group if r["seed"] == seed]
                assert len(sub) == len(NAMES) and {r["name"] for r in sub} == set(NAMES)
                totals.append(sum(int(r[key]) for r in sub))
            result[key], result[key+"_sd"] = mean(totals), stdev(totals)
        ans.append(result)
    write(OUT/"encoder_summary.csv", ans)
    return ans


def offline():
    rows = encoder_table()
    time = [r for r in rows if r["arm"] == "path_time"]
    dist = {(r["name"], int(r["age"])): r for r in read("distance.csv")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 6.65),
                              gridspec_kw={"width_ratios": [1, 1.13]})
    fig.subplots_adjust(left=.105, right=.96, bottom=.19, top=.74, wspace=.36)
    header(fig, "How far can a 256-entry table remember?",
           "Fast trace replay  /  Only earlier, committed pointer values can create a path. The rankers see the same candidates.")
    a.set_title("A    Reach by table replacement policy")
    a.set_axisbelow(True)
    for x, age in enumerate([0, 20, 24, 28]):
        for y, n in enumerate(WALKS):
            k = int(dist[n, age]["timely"])
            a.add_patch(plt.Rectangle((x-.49, y-.48), .98, .96, ec="none",
                                      fc=plt.cm.BuGn(.1+.82*(k/18000)**.55)))
            a.text(x, y, f"{k:,}", va="center", ha="center", fontsize=12,
                   weight="bold" if k else "normal", color="white" if k>9000 else INK)
    a.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), ylabel="Nodes in the shuffled list",
          xlabel="Protection against lower-priority writes (cycles)")
    a.set_xticks(range(4), ["None", "2²⁰", "2²⁴", "2²⁸"])
    a.set_yticks(range(4), list(WALKS.values()))
    b.set_title("B    Two output slots per granted query")
    b.set_axisbelow(True)
    b.grid(axis="x", color=RULE)
    for i, r in enumerate(time):
        u, v = r["equal_two"], r["charged_two"]
        b.plot([u, v], [i, i], color=RULE, lw=4)
        b.scatter(u, i, facecolor="white", edgecolor=BLUE, s=84, lw=1.6, zorder=3)
        b.scatter(v, i, color=RED, s=28, zorder=4)
        b.text(16500, i, f"{v:,.0f}", va="center", ha="left", weight="bold", size=9.5)
    b.set_yticks(range(len(time)), [KINDS[r["kind"]]+"   "+r["first"]+" cy" for r in time])
    b.set(xlim=(6500, 18800), ylim=(7.6, -.6), xlabel="Timely targets across ten test inputs")
    b.set_xticks([8000, 10000, 12000, 14000, 16000])
    b.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    b.scatter([], [], facecolor="white", edgecolor=BLUE, s=70, label="Shared delay")
    b.scatter([], [], color=RED, s=28, label="Modeled delay")
    b.legend(loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(.025, 1.018), fontsize=9)
    save(fig, "memory",
         "A   Distinct targets at a 28-cycle handoff.     B   Timing objective, five-fit means. Reported cycles assume a full path and no queueing.")

def effects():
    rows = read("live.csv")
    assert len(rows) == 5*len(NAMES)*(len(ARMS)+1)
    seeds = {r["seed"] for r in rows}
    inputs = {r["name"]: r for f in ("../temporal/inputs.csv","fresh_inputs.csv") for r in read(f)}
    means = []
    for n, arm in product(NAMES, ["b_only", *ARMS]):
        group = [r for r in rows if r["name"] == n and r["arm"] == arm]
        assert {r["seed"] for r in group} == seeds and len(group) == len(seeds) == 5
        for r in group:
            assert int(r["net"]) == int(r["gained"])-int(r["lost"])
            assert int(r["roi_insts"]) == 2000000
            r["ipc_vs_nopf_pct"] = 100*(float(inputs[n]["nopf_cycles"])/float(r["cycles"])-1)
        result = dict(name=n, arm=arm, wins=sum(float(r["cycles_saved"])>0 for r in group),
                      losses=sum(float(r["cycles_saved"])<0 for r in group))
        for key in group[0]:
            if key in "name window seed arm train_input run model_sha256".split():
                continue
            values = [float(r[key]) for r in group if r[key] != ""]
            result[key] = mean(values) if values else ""
            if key in ("ipc_vs_b_pct","cycles_saved","pending_saved","gained","lost","net","dram_vs_b_pct"):
                result[key+"_sd"] = stdev(values) if len(values)>1 else ""
        means.append(result)
    write(OUT/"effects.csv", means)
    return {(r["name"],r["arm"]): r for r in means}


def variation():
    rows = read("live.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    index = {(r["name"],r["arm"],int(r["seed"])):r for r in rows}
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 6.5), sharey=True)
    fig.subplots_adjust(left=.106, right=.965, top=.69, bottom=.20, wspace=.16)
    header(fig, "Which decisions change across training seeds?",
           "24,576-node walk   /   Each fit sees the same list. The measured window has no DRAM reads or writes.")
    y = np.arange(len(seeds))
    for ax, (title,key,label) in zip(axs, [
            ("A    Gate A", "grants", "Percent of table hits granted"),
            ("B    Issued by A", "learned_local_sent", "Packets"),
            ("C    IPC vs Fast + B", "ipc_vs_b_pct", "Percent")]):
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE)
        ax.set_yticks(y, seeds)
        ax.set_ylim(len(seeds)-.45,-.65)
        for offset, (arm, name), color in zip((-.155,.155), ARMS.items(), (JADE,RED)):
            group = [index["walk_small",arm,s] for s in seeds]
            assert all(float(r["dram_bytes_per_ki"])==0 for r in group)
            if key == "grants":
                values = [100*int(r["learned_jump_grants"])/int(r["learned_jump_hits"]) for r in group]
            else:
                values = [float(r[key]) for r in group]
            ax.barh(y+offset, values, height=.24, color=color, label=name)
        ax.set_xlabel(label)
        ax.locator_params(axis="x", nbins=5)
        if key=="learned_local_sent":
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axs[0].set_ylabel("Training seed")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.085,.855), ncol=2, frameon=False)
    save(fig, "variation", "Grant rates precede per-hop scoring, translation, duplicate filtering and competition for the shared issuer. A grant may produce no packet.")


def live():
    table = effects()
    variation()
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 7.1), sharey=True,
                           gridspec_kw={"width_ratios":[1.25, 1, 1]})
    fig.subplots_adjust(left=.16, right=.96, top=.765, bottom=.165, wspace=.23)
    header(fig, "What does temporal A add to Fast + B?",
           "gem5   /   Two million measured instructions per run. Points show five-fit means and bars show one sample standard deviation.")
    y = np.arange(len(NAMES))
    for j, (ax, key, title, label) in enumerate(zip(
            axs, ("ipc_vs_b_pct","net","dram_vs_b_pct"),
            ("A    IPC change", "B    Net timely loads", "C    DRAM traffic change"),
            ("Percent", "Loads per run", "Percent per 1,000 instructions"))):
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.axvline(0, color=MUTE, lw=1)
        ax.set_yticks(y, list(NAMES.values()))
        ax.grid(axis="y", color=RULE, linewidth=.8)
        ax.set_ylim(len(NAMES)-.45,-.65)
        ax.axhline(3.5, color=INK, lw=.8)
        for offset, (arm, name), color, marker in zip((-.14, .14), ARMS.items(),
                                                       (JADE, RED), ("o","D")):
            rr = [table[n,arm] for n in NAMES]
            values = np.array([float(r[key]) if r[key]!="" else np.nan for r in rr])
            sd = np.array([r[key+"_sd"] or 0. for r in rr])
            ok = np.isfinite(values)
            ax.errorbar(values[ok], y[ok]+offset, xerr=sd[ok], fmt=marker, color=color,
                        label=name, ms=5, capsize=2.5, lw=1.4)
            if offset < 0:
                for i in np.flatnonzero(~ok):
                    ax.text(.54, i, "Zero baseline", va="center", fontsize=9,
                            color=MUTE, transform=ax.get_yaxis_transform())
        ax.set_xlabel(label)
        ax.margins(x=.12)
        ax.locator_params(axis="x", nbins=5)
        if j==1:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.965,.862), ncol=2, frameon=False, fontsize=9)
    save(fig, "live",
         "All differences use the same fit of Fast + B. Net timely loads count gains minus losses on the NoPF miss set. The first four lists repeat.")


def delay():
    rows = read("delay.csv")
    links = read("delay_link.csv")
    lookup = {(r["arm"], r["seed"]): r for r in links}
    assert len(rows) == len(links) == len(lookup) == 10
    assert all(r["name"]=="walk_test" and r["cohort"]=="gained" for r in rows)
    assert all(r["name"]=="walk_test" and r["cohort"]=="link" for r in links)
    means = []
    for arm in ARMS:
        rr = [r for r in rows if r["arm"]==arm]
        assert len({r["seed"] for r in rr})==5
        for r in rr:
            link = lookup[arm, r["seed"]]
            assert r["plan_sha256"] == link["paired_plan_sha256"]
            for k in ("targets", "planned_cycles", "control", "observed", "observed_gain"):
                assert r[k] == link[k]
            for a in (r, link):
                assert a["status"]=="complete" and int(a["hold_applied"])==int(a["targets"])
                assert int(a["hold_applied_cycles"])==int(a["planned_cycles"])
        result = dict(arm=arm)
        for k in ("targets planned_cycles control_cycles observed_cycles observed_gain").split():
            vs = [float(r[k]) for r in rr]
            result[k], result[k+"_sd"] = mean(vs), stdev(vs)
        for field, group in (("key",rr), ("next",[lookup[arm,r["seed"]] for r in rr])):
            for k in ("newly_timely control_target_pending observed_target_pending delayed_cycles "
                      "extra_cycles extra_target_pending extra_target_preissue extra_target_returned "
                      "extra_pending extra_preissue extra_returned").split():
                vs = [float(r[k]) for r in group]
                result[field+"_"+k], result[field+"_"+k+"_sd"] = mean(vs), stdev(vs)
        means.append(result)
    write(OUT/"delay_summary.csv", means)
    fig, axs = plt.subplots(1, 2, figsize=(13.2, 6.8), sharex=True)
    fig.subplots_adjust(left=.09, right=.96, top=.72, bottom=.20, wspace=.20)
    header(fig, "Two loads share a line. Which result holds up the core?",
           "98,304 nodes   /   Apply the same service delay to either the key or the next pointer on exactly the same visits.")
    for ax, arm in zip(axs, ARMS):
        rr = [r for r in rows if r["arm"]==arm]
        ax.set_title(ARMS[arm]+"    ·    "+f'{mean(int(r["targets"]) for r in rr):,.0f}'+" pairs per run")
        y = np.arange(5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE)
        ax.axvline(0, color=MUTE, lw=.9)
        ax.barh(y-.17, [float(r["observed_gain"])/1.e6 for r in rr], height=.26,
                color=BLUE, label="Cycles saved by adding A")
        ax.barh(y+.17, [float(lookup[arm, r["seed"]]["extra_cycles"])/1.e6 for r in rr],
                height=.26, color=RED, label="Extra cycles after delaying next")
        ax.scatter([float(r["extra_cycles"])/1.e6 for r in rr], y, color=JADE,
                   marker="D", s=49, label="Extra cycles after delaying key", zorder=3)
        ax.set_yticks(y, [r["seed"] for r in rr])
        ax.invert_yaxis()
        ax.set_xlabel("Elapsed CPU cycles (millions)")
        ax.locator_params(axis="x", nbins=6)
        ax.margins(x=.09)
    axs[0].set_ylabel("Training seed")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.078,.857), ncol=3, frameon=False)
    save(fig, "delay", "Each intervention reruns the full observation window. Other loads can move in time, so the three effects are not additive.")


def architecture():
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(14, 8.4))
    header(fig, "Two ways to get ahead of a dependent load",
           "Fast stays on. Independent Indicator scores control temporal A and indirect B. Either path can run while the other is idle.")
    ax = fig.add_axes([.035,.08,.93,.76])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def box(x, y, w, h, title, body, color=INK, fill="#F2F6FA"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1,rounding_size=1",
                                    fc=fill, ec="none"))
        ax.text(x+1.5,y+h-2.3,title,weight="bold",size=12.3,color=color,va="top")
        ax.text(x+1.5,y+h-5.4,body,size=10.9,linespacing=1.45,va="top")

    def arrow(x, y, u, v, color=MUTE):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.5,
                    color=color,shrinkA=0,shrinkB=0,mutation_scale=12))

    def lane(y, color, title, note):
        ax.text(1,y,title,size=13,weight="bold",color=color,va="center")
        ax.text(24,y,note,size=11.4,color=MUTE,va="center")

    lane(62, INK, "Fast   /   always on", "Stride at L1 and SPP at L2 continue to issue on their own events.")
    ax.plot([1,99],[59,59],color=RULE)
    lane(55, JADE, "A   /   repeated path", "An L1 miss finds a saved path before the current next pointer returns.")
    lane(33, BLUE, "B   /   shared value", "One early read can supply indices for two consumer addresses.")
    for y, color, fill, cards in [
        (37,JADE,"#E3F3EF",[
            ("Train at retirement","Compare returned words\nwith the next node's address.\nStop on a mismatch."),
            ("Temporal memory","256 tagged rows. Preserve\nselected paths on collision.\nRecover hops 2 through 5."),
            ("Indicator A","6 → 2 → 1 or 6 → 8 → 1\nAge, service, length and\nrepeat agreement."),
            ("Neural path scorer","14 → 2 → 1 per hop. Rank\nstored offsets and submit\nup to four line addresses.")]),
        (15,BLUE,"#EAF0FB",[
            ("Learn a relation","Cross-attention scores prior\nproducers. Check the value\nto address transform."),
            ("Predict a root","Track the producer stream.\nMatch consumer relations\nfor an early index read."),
            ("Indicator B","12 → 8 → 6, use B score.\nReuse a published decision\nor score a new root."),
            ("Use the actual index","Read ahead, then apply\neach verified transform.\nSubmit up to two lines.")])]:
        for i,(title,body) in enumerate(cards):
            x=1+25*i
            box(x,y,23,14.6,title,body,color,fill)
            if i<3:
                arrow(x+23,y+7.3,x+25,y+7.3,color)
    arrow(50,14.3,50,11.4)
    box(1,0,98,11,"Shared resources",
        "32 byte MAC lanes   •   8 decisions   •   address translation and duplicate checks   •   8 output slots   •   ML requests go to L2")
    save(fig, "architecture",
         "Weights are fixed during execution. Only retired observations can update A. A miss without a matching row never invokes its networks.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parts", nargs="+", default=["architecture","offline","live","delay"],
                   choices=["architecture","offline","live","delay"])
    for part in p.parse_args().parts:
        {"architecture":architecture, "offline":offline, "live":live, "delay":delay}[part]()
