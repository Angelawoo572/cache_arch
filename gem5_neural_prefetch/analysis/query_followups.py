"""Matched lead policies, repeated field decisions and scope of the 21 inputs."""
from statistics import geometric_mean
import argparse
import numpy as np
from query_plots import (plt, OUT, read, INK, JADE, BLUE, RED, GOLD, PURPLE, MUTE, RULE,
                         header, save, LABELS, SEEDS, runs)
from retain_plots import LABELS as PREVIOUS
from query_runs import online


def ratio(rows,n,arm,s,base="old"):
    before=rows[n,base,0 if base=="fast" else s]
    return float(before["cycles"])/float(rows[n,arm,s]["cycles"])


def gates():
    fig=plt.figure(figsize=(13.9,6.9))
    header(fig,"Changing the lead can send two walks to the same query",
           "Only one walk gets credit for a future key in the revised objective. All three live tests use single-head cross-attention.")
    ax=fig.add_axes([.087,.243,.371,.467])
    val=read(OUT/"unique.csv")
    idx=np.arange(len(SEEDS))
    ax.set_title("Early validation   /   duplicate launches")
    initial={int(r["seed"]):int(r["original_duplicates"]) for r in val if int(r["original_chosen"])}
    revised={int(r["seed"]):int(r["duplicates"]) for r in val if int(r["chosen"])}
    bars=ax.bar(idx,[initial[s] for s in SEEDS],.52,color=BLUE,zorder=3)
    ax.bar_label(bars,color=INK,padding=5)
    ax.grid(axis="y",color=RULE)
    ax.set_xticks(idx,SEEDS)
    ax.set_xlabel("Training seed")
    ax.set_ylim(0,max(initial.values())*1.23)
    if not any(revised.values()):
        ax.text(.03,.896,"Revised gate   ·   zero in all five fits",transform=ax.transAxes,
                color=JADE,fontsize=10.2,weight="bold")
    else:
        ax.scatter(idx,[revised[s] for s in SEEDS],color=JADE,zorder=4)
    ax=fig.add_axes([.565,.243,.383,.467])
    ax.set_title("Four gem5 inputs   /   IPC ratio vs previous A")
    for pos,(prefix,arm,desc,c,mark) in enumerate([
            ("transfer_","q_cross","Original",BLUE,"o"),("lead_","q_lead","Fixed 8",PURPLE,"s"),
            ("unique_","q_unique","Revised",JADE,"D")]):
        rows=runs(prefix)
        v=[geometric_mean(ratio(rows,n,arm,s) for n in LABELS) for s in SEEDS]
        x=idx+.18*(pos-1)
        ax.scatter(x,v,color=c,marker=mark,s=59,zorder=4,label=f"{desc}   {geometric_mean(v):.2f}×")
        ax.vlines(x,1,v,color=c,zorder=2,lw=1,alpha=.55)
    ax.set_xticks(idx,SEEDS)
    ax.set_xlabel("Training seed")
    ax.set_ylim(.98,2.255)
    ax.grid(axis="y",color=RULE)
    ax.legend(frameon=True,edgecolor="white",facecolor="white",framealpha=1,loc="lower center",ncol=3,
              columnspacing=.87,handletextpad=.23,fontsize=9.2)
    fig.text(.045,.107,"The revised gate chose lead 16 or skipped. The fixed-8 check kept the gate latency. Ratios are geometric means over matched simulations.",color=MUTE)
    save(fig,"gate","Left   ·   5,219 eligible sources per fit in early validation.     Right   ·   4 programs × 5 fits per policy. The revised calibration followed inspection of the original test results.")


def scope():
    rows=runs("")
    labels={**LABELS,**PREVIOUS,"index1":"Single index","index2":"Double index"}
    extra=[n for n in labels if n not in LABELS]
    assert {n for n,arm,s in rows}==set(labels)
    out=[]
    for tag,names in (("four",list(LABELS)),("other",extra),("all",list(labels))):
        points=[(n,s) for n in names for s in SEEDS]
        cases=[rows[n,"q_cross",s] for n,s in points]
        def total(k):
            return sum(float(r.get(k) or 0) for r in cases)
        d=dict(group=tag,inputs=len(names),pairs=len(cases))
        for base in ("fast","b_only","old"):
            v=[ratio(rows,n,"q_cross",s,base) for n,s in points]
            d.update({base+"_ipc_pct":100*(geometric_mean(v)-1),base+"_wins":sum(x>1 for x in v),
                      base+"_ties":sum(x==1 for x in v),base+"_losses":sum(x<1 for x in v)})
        for k in ("learned_query_eligible","learned_query_keys","learned_query_observations",
                  "learned_query_update_full","cycles_vs_old","pending_vs_old","old_gained","old_lost","old_net"):
            d[k]=total(k)/len(SEEDS)
        d.update(accuracy=100*total("useful")/total("issued"),
                 timeliness=100*total("useful")/(total("useful")+total("late_issues")),
                 coverage=100*total("timely")/total("original_misses"))
        out.append(d)
    online.write(OUT/"scope.csv",out)
    fig=plt.figure(figsize=(14,8.1))
    header(fig,"Where does the new query path change IPC?",
           "Single-head cross-attention vs the previous temporal A on the same program and fit. Each panel uses its own horizontal scale.")
    for panel,names in enumerate((list(LABELS),extra)):
        ax=fig.add_axes([.16,.436,.277,.292] if not panel else [.708,.151,.214,.585])
        ax.set_title("Four branching layouts" if not panel else "Seventeen other inputs")
        v=np.array([100*(geometric_mean(ratio(rows,n,"q_cross",s) for s in SEEDS)-1) for n in names])
        y=np.arange(len(names))
        ax.axvline(0,color=MUTE,lw=1)
        ax.barh(y,v,color=[JADE if x>0 else RED for x in v],height=.55,zorder=3)
        ax.scatter(v,y,color=[JADE if x>0 else RED if x<0 else MUTE for x in v],s=15,zorder=4)
        ax.set_yticks(y,[labels[n] for n in names],fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("IPC change (%)")
        ax.grid(axis="x",color=RULE)
        pad=max(abs(v))*.075
        ax.set_xlim(min(0,min(v))-pad,max(0,max(v))+pad)
        for i,x in enumerate(v):
            value="0" if x==0 else (f"{x:+.4f}" if panel else f"{x:+.1f}")
            ax.text(1.045,i,value,transform=ax.get_yaxis_transform(),ha="left",va="center",
                    fontsize=9.25,color=JADE if x>0 else RED if x<0 else MUTE)
    for j,(d,desc) in enumerate(zip(out,["Four branching layouts","Other inputs","All inputs"])):
        yy=.279-j*.060
        fig.text(.067,yy,desc,fontsize=11.5,color=INK)
        fig.text(.337,yy,f"{d['old_ipc_pct']:+.4f}%",fontsize=11.5,weight="bold",color=INK,ha="right")
        fig.text(.467,yy,f"{int(d['learned_query_eligible']*len(SEEDS)):,}",fontsize=11.5,color=BLUE,ha="right")
    fig.text(.337,.335,"IPC change",color=MUTE,ha="right")
    fig.text(.467,.335,"Eligible starts",color=MUTE,ha="right")
    save(fig,"scope","Geometric mean across five training seeds. Eligible starts are totals across those fits. An ineligible query can still update observation state and affect simulator event timing.")


def reuse():
    rows={r["arm"]:r for r in read(OUT/"paired.csv") if r["group"]=="four"}
    fig=plt.figure(figsize=(13.8,6.55))
    header(fig,"When can A reuse a previous field decision?",
           "A full input match returns the winning position. The new node still supplies the pointer. Every lookup adds three cycles.")
    arms=["q_cross","reuse_cross","q_mlp","reuse_mlp"]
    names=["Cross","Cross + reuse","MLP","MLP + reuse"]
    colors=[BLUE,JADE,BLUE,JADE]
    for j,(field,title,fmt) in enumerate([("ipc_ratio_old","IPC vs previous A",".3f"),("macs_per_load","System MACs per load",".1f")]):
        ax=fig.add_axes([.141+.477*j,.273,.31,.436])
        v=[float(rows[k][field]) for k in arms]
        ax.set_title(title)
        bars=ax.barh(np.arange(4),v,height=.61,color=colors,zorder=3)
        ax.invert_yaxis()
        ax.set_yticks(np.arange(4),names)
        ax.set_xlim(0,1.25*max(v))
        ax.grid(axis="x",color=RULE)
        ax.bar_label(bars,labels=[format(x,fmt)+("" if j else "×") for x in v],color=INK,padding=5)
    for j,arm in enumerate(("reuse_cross","reuse_mlp")):
        r=rows[arm]
        hits=float(r["learned_query_reused"])
        computed=float(r["learned_query_scored"])
        fig.text(.15+.48*j,.139,f"{names[1+2*j]}    ·    {100*hits/(hits+computed):.1f}% of completed choices reused",color=JADE,weight="bold")
    save(fig,"reuse","Four branching layouts and five fits. Both networks use the original lead gate. The 128-entry table adds 4,743 bytes. IPC ratios use equal weights. MACs use total loads.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("figures",nargs="*",default=["gates","scope","reuse"])
    for name in parser.parse_args().figures:
        {"gates":gates,"scope":scope,"reuse":reuse}[name]()
