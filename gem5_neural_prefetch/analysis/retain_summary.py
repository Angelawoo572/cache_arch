"""Pair rank decisions with performance. No training or parameter changes."""
from statistics import mean, stdev, geometric_mean
import numpy as np
from retain_plots import COLOR, SHORT, LABELS, plt, header, save, RULE, INK, SLATE
from retain_runs import EVAL, OUT, SEEDS, online, read

ARMS=("gru","cross","mlp","cnn")
KEYS=("ipc_vs_old_pct","ipc_vs_b_pct","ipc_vs_fast_pct","ipc_vs_nopf_pct")
GROUPS={"all":EVAL,"new":list(k for k in EVAL if k.startswith("unseen_")),
        "trees":["tree","tree_confirm","branch_test","unseen_tree"],
        "large_lists":["walk64","walk128","walk_test","unseen_walk"],
        "hashes":["hash","bucket_test"]}


def paired():
    rows=read(OUT/"live.csv")
    index={(r["name"],r["arm"],int(r["seed"])):r for r in rows}
    assert len(rows)==len(index)==len(EVAL)*(len(ARMS)+2)*len(SEEDS)
    dips=[]
    for g,names in GROUPS.items():
        for a in ("hot",*ARMS):
            z=dict(group=g,arm=a,inputs=len(names),fits=len(SEEDS))
            group=[index[n,a,s] for n in names for s in SEEDS]
            for metric in KEYS:
                perf=[geometric_mean(1+float(index[n,a,s][metric])/100 for n in names) for s in SEEDS]
                z[metric]=100*(geometric_mean(perf)-1)
                z[metric+"_seed_sd"]=100*stdev(perf)
            z["positive_inputs_vs_old"]=sum(mean(float(index[n,a,s]["ipc_vs_old_pct"])
                                               for s in SEEDS)>0 for n in names)
            z["positive_pairs_vs_old"]=sum(float(r["cycles_vs_old"])>0 for r in group)
            z["negative_pairs_vs_old"]=sum(float(r["cycles_vs_old"])<0 for r in group)
            z["macs_per_load"]=sum(float(r["learned_macs"]) for r in group)/sum(
                float(r["load_commits"]) for r in group)
            z["mean_net_vs_b"]=sum(int(r["net"]) for r in group)/len(SEEDS)
            z["mean_net_vs_old"]=sum(int(r["old_net"]) for r in group)/len(SEEDS)
            for k in ("issued","useful","late_issues","original_misses","timely"):
                z[k]=sum(int(float(r[k])) for r in group)/len(SEEDS)
            z["accuracy"]=100*z["useful"]/z["issued"]
            z["timeliness"]=100*z["useful"]/(z["useful"]+z["late_issues"])
            z["coverage"]=100*z["timely"]/z["original_misses"]
            for k in ("dram_vs_b_pct","dram_vs_old_pct"):
                z["mean_"+k]=mean(float(r[k]) for r in group if r[k]!="")
            dips.append(z)
    online.write(OUT/"groups.csv",dips)
    specs={(r["kind"],int(r["seed"])):r for r in read(OUT/"integer.csv")}
    result=[]
    for n in LABELS:
        for a in ARMS:
            for s in SEEDS:
                r=index[n,a,s]
                val=specs[a,s]
                hits,grants,sent=[int(r["learned_jump_"+k]) for k in ("hits","grants","proposed")]
                hops={f"hop{i}":int(r[f"learned_hop_{i}"]) for i in range(2,6)}
                assert sum(hops.values())==sent
                result.append(dict(name=n,arm=a,seed=s,gate_cut=val["gate_cut"],rank_cut=val["rank_cut"],
                                   hits=hits,grants=grants,proposals=sent,**hops,
                                   admission_pct=100*grants/hits if hits else "",
                                   mean_degree=sent/grants if grants else "",
                                   mean_hop=sum(i*v for i,v in enumerate(hops.values(),2))/sent if sent else "",
                                   **{k:r[k] for k in (*KEYS,"cycles","net","old_net",
                                                       "learned_local_sent","learned_use_local",
                                                       "learned_mac_drops","macs_per_load")}))
    online.write(OUT/"decisions.csv",result)
    return result


def plot(rows):
    d={(r["arm"],r["seed"]):r for r in rows if r["name"]=="walk_small"}
    fig=plt.figure(figsize=(13.6,8.15))
    header(fig,"How far does A jump on the cache-resident list?",
           "One point per fit on the same 24,576 nodes. The fourth and fifth hops are the farthest positions in each saved path.")
    panels=[(.17,.18,"Gate A grants","% of path hits"),(.402,.19,"Proposals","Per granted path"),
            (.64,.125,"Hops 4–5","Thousands"),(.808,.15,"IPC vs Fast+B","Change (%)")]
    for p,(l,w,title,unit) in enumerate(panels):
        ax=fig.add_axes([l,.134,w,.62])
        ax.set_ylim(22.8,-.8)
        ax.set_title(title,fontsize=11.5)
        ax.grid(axis="x",color=RULE,lw=.75)
        ax.set_xlabel(unit)
        ax.set_yticks([i*6+j for i in range(4) for j in range(5)])
        ax.set_yticklabels([str(s) for _ in ARMS for s in SEEDS] if p==0 else [],fontsize=9.4)
        for i,a in enumerate(ARMS):
            for j,s in enumerate(SEEDS):
                r=d[a,s]
                v=[r["admission_pct"],r["mean_degree"],(r["hop4"]+r["hop5"])/1000,
                   float(r["ipc_vs_b_pct"])][p]
                if i and not j:ax.axhline(6*i-1,lw=.8,c=RULE)
                if p==0 and j==2:
                    ax.text(-.37,6*i+2,{"cross":"A2","gru":"A1"}.get(a,SHORT[a]),
                            transform=ax.get_yaxis_transform(),color=COLOR[a],weight="bold",
                            va="center",ha="right")
                ax.plot([0,v],[6*i+j]*2,color=COLOR[a],lw=1.7,alpha=.6,zorder=2)
                ax.scatter(v,6*i+j,color=COLOR[a],s=22,zorder=3)
        if p==0:ax.set_xlim(-2,104)
        if p==1:ax.set_xlim(-.08,4.15)
        if p==3:ax.axvline(0,color=INK,lw=.8)
    for i,a in enumerate(ARMS):
        fig.text(.16+i*.197,.816,"●  "+SHORT[a],color=COLOR[a],weight="bold",fontsize=11)
    save(fig,"decisions","Counts are temporal proposals before translation, duplicate suppression and issue. Fit variation changes both the gate and the scorer. It cannot isolate either effect.")


if __name__=="__main__":
    plot(paired())
