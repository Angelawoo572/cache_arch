"""Figures for the path memory, architecture comparison and matched live tests."""
import argparse
import numpy as np
from matplotlib.patches import FancyBboxPatch
from path_results import plt, INK, MUTE, RULE, JADE, RED, BLUE, header
from retain_runs import OUT, read, selected

GOLD="#A36B09"
SLATE="#7A8F9D"
LIGHT="#E1F5F1"
PALE="#EDF4FC"
GRAY="#F0F4F7"
FAMILIES={"mlp":"MLP","cnn":"CNN","tcn":"TCN","resnet":"Residual","rnn":"RNN",
          "attention1":"Self-attention ×1","attention2":"Self-attention ×2",
          "cross":"Cross-attention ×1","cross2":"Cross-attention ×2","gru":"GRU",
          "lstm":"LSTM","gnn":"GNN","encdec":"Encoder–decoder"}
LABELS={"walk_small":"List   24,576","walk64":"List   65,536","walk_test":"List   98,304",
        "walk128":"List   131,072","list":"First walk  1","cold_test":"First walk  2",
        "tree":"Tree   1,048,576","branch_test":"Tree   524,288","tree_confirm":"Tree   786,432",
        "hash":"Hash","bucket_test":"Deeper hash","csr":"CSR gather","stride":"Stride",
        "unseen_walk":"New list   114,688","unseen_tree":"New tree   393,216"}
COLOR={"cnn":"#7445A3","gru":BLUE,"cross":RED,"mlp":JADE,"hot":SLATE}
SHORT={"cnn":"CNN","gru":"A1   GRU","cross":"A2   Cross-attention","mlp":"MLP","hot":"Previous A"}


def save(fig,stem,note):
    fig.text(.045,.032,note,color=MUTE,fontsize=9.5)
    fig.savefig(OUT/(stem+".png"),facecolor="white",dpi=160)
    plt.close(fig)


def scheme():
    fig=plt.figure(figsize=(14,8.5))
    ax=fig.add_axes([0,0,1,1])
    ax.axis("off")
    ax.set(xlim=(0,14),ylim=(0,8.5))
    ax.text(.48,7.94,"A remembers where a pointer chain went last time",size=21,weight="bold")
    ax.text(.5,7.52,"At P, the next link Q may still be in memory. A previous traversal can already name R through U.",size=12,color=MUTE)
    def box(x,y,w,h,title,body,fill=GRAY,color=INK):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.025,rounding_size=0.075",
                                   facecolor=fill,edgecolor="none"))
        ax.text(x+.15,y+h-.31,title,color=color,size=11.9,weight="bold")
        ax.text(x+.15,y+h-.51,body,va="top",linespacing=1.46,size=10.15,color=INK)
    def edge(x,y,x2,y2,color=MUTE):
        ax.annotate("",xy=(x2,y2),xytext=(x,y),
                    arrowprops=dict(arrowstyle="-|>",color=color,lw=1.4,mutation_scale=13))
    def label(y,s,c):
        ax.text(.5,y,s,size=10,color=c,weight="bold")
    label(7.04,"RETIREMENT     /     update from observed values",JADE)
    box(.5,5.48,3.55,1.30,"Observe a linked visit","P → Q → R → S → T → U\nA returned word must name the next visit.")
    box(4.47,5.48,3.95,1.30,"Learn which paths to keep","Quantized priority from the linked prefix\nProtect the stronger entry on collision.",LIGHT,JADE)
    box(8.84,5.48,4.63,1.30,"256 rows   ·   4 candidate offsets","Key by source address and PC tag.\nStore hops 2–5, service history and stability.",LIGHT,JADE)
    edge(4.06,6.13,4.45,6.13)
    edge(8.43,6.13,8.82,6.13,JADE)
    label(5.05,"DEMAND     /     start at the L1 miss",BLUE)
    box(.5,3.21,2.32,1.53,"Lookup at P","Match a saved path.\nDecode up to four\nrelative line addresses.",PALE,BLUE)
    box(3.22,3.21,2.62,1.53,"Gate A   ·   9 → 4 → 1","Is any hop likely to help?\n40 MACs per table hit\n6 cycles before queuing",PALE,BLUE)
    box(6.24,3.21,4.14,1.53,"One shared scorer per design","A1   GRU scans candidate hops.\nA2   A query attends to the saved hops.\nMLP scores each hop independently.",PALE,BLUE)
    box(10.78,3.21,2.69,1.53,"A   ·   temporal jumps","Score, filter and sort.\nEmit 0–4 destinations.\nAdd each offset to P’s line.",PALE,BLUE)
    edge(2.84,3.98,3.2,3.98,BLUE)
    edge(5.86,3.98,6.22,3.98,BLUE)
    edge(10.4,3.98,10.76,3.98,BLUE)
    ax.plot([11.9,11.9,1.64],[5.47,5.31,5.31],color=JADE,lw=1.4)
    edge(1.64,5.31,1.64,4.76,JADE)
    label(2.80,"OTHER ADDRESS SOURCES     /     independent decisions",INK)
    box(.5,1.02,2.32,1.49,"Fast","Stride + SPP\nAlways active",GRAY)
    box(3.22,1.02,3.51,1.49,"Gate B and B   ·   unchanged","Learn producer–consumer links.\nStart one root early and use its\nvalue for up to two consumers.",GRAY)
    box(7.13,1.02,3.25,1.49,"A   ·   returned fields","Score pointer fields in parallel.\nReuse identical decisions.\nRead the current returned value.",LIGHT,JADE)
    box(10.78,1.02,2.69,1.49,"ML issue to L2","Translation, duplicate\nchecks and eight shared\noutput slots for A and B.","#FFF1DB",GOLD)
    edge(12.1,3.19,12.1,2.53,BLUE)
    edge(10.4,1.74,10.76,1.74,JADE)
    ax.plot([4.98,4.98,12.12],[1,.76,.76],lw=1.4,color=MUTE)
    edge(12.12,.76,12.12,1)
    save(fig,"architecture","A keeps paths, field histories and recent decisions in hardware. All weights stay fixed during execution. Fast uses its own conventional prefetch logic.")


def memory():
    rows={(r["name"],r["arm"],int(r["slots"])):r for r in read(OUT/"distance.csv") if r["delay"]=="21"}
    cuts={(r["name"],int(r["max_age_loads"])):r for r in read(OUT/"distance_cuts.csv")
          if (r["slots"],r["arm"],r["delay"])==("256","neural","21")}
    fig=plt.figure(figsize=(13.4,6.35))
    header(fig,"Which paths survive long enough to help?",
           "Distinct residual demands reachable before Gate A, assuming 21 cycles plus observed memory service.")
    items=["unseen_walk","unseen_tree","bucket_test"]
    for i,n in enumerate(items):
        ax=fig.add_axes([.06+i*.32,.28,.255,.445])
        ax.set_title(LABELS[n])
        x=np.arange(3)
        for j,(a,col) in enumerate([("memo",SLATE),("neural",JADE)]):
            y=[int(rows[n,a,k]["reach"]) for k in (64,128,256)]
            bars=ax.bar(x+(j-.5)*.36,y,width=.33,color=col,zorder=3)
            if n=="unseen_walk":
                if j:
                    for t,value in enumerate(y):
                        ax.text(t,value+max(y)*.025,f"{value:,}",ha="center",fontsize=10)
            else:
                ax.bar_label(bars,labels=[f"{k:,}" for k in y],color=col,fontsize=10,padding=3)
        ax.set_xticks(x,["64","128","256"])
        ax.set_ylim(0,max(y)*1.20)
        ax.set_xlabel("Table entries")
        ax.set_yticks([])
        info=cuts[n,65536]
        assert info["lost_reach_min"]==info["lost_reach_max"]
        fig.text(.06+i*.32,.137,f'{int(info["lost_reach_min"]):,} / {int(info["reach"]):,} require a path older than',size=10.3,color=INK)
        fig.text(.06+i*.32,.101,"65,536 intervening retired loads at 256 entries.",size=9.6,color=MUTE)
    fig.text(.06,.802,"■  Previous replacement",color=SLATE,weight="bold")
    fig.text(.25,.802,"■  Learned retention",color=JADE,weight="bold")
    save(fig,"memory","Labels count opportunities on recorded demand streams. The age diagnostic masks old hits while keeping the original table contents.")


def networks():
    by={r["kind"]:r for r in read(OUT/"timing_effects.csv") if r["name"]=="macro"}
    screen={r["arm"]:r for r in read(OUT/"all_models.csv")}
    cost={r["kind"]:r for r in read(OUT/"cost.csv")}
    names=sorted(by,key=lambda k:float(by[k]["score"]),reverse=True)
    fig=plt.figure(figsize=(13.4,7.65))
    header(fig,"A more expensive scorer has less time to prefetch",
           "Early inputs only. Validation averages five fits. Full gem5 compares the same first fit on all three training windows.")
    y=np.arange(len(names))
    left=fig.add_axes([.178,.132,.31,.626])
    middle=fig.add_axes([.53,.132,.132,.626])
    right=fig.add_axes([.735,.132,.215,.626])
    for ax in (left,middle,right):
        ax.set_ylim(len(names)-.5,-.5)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.grid(axis="x",color=RULE,linewidth=.7,zorder=0)
        for j,n in enumerate(names):
            if n in COLOR:ax.axhspan(j-.46,j+.46,color=GRAY,zorder=-1)
    left.set_yticklabels([FAMILIES[k] for k in names],fontsize=10.5)
    left.set_title("Timely validation score")
    middle.set_title("First issue")
    right.set_title("IPC vs previous A")
    left.set_xlabel("Mean score across inputs")
    middle.set_xlabel("Cycles  ·  4 hops")
    right.set_xlabel("Geometric mean change (%)")
    left.set_xlim(.46,.73)
    left.set_xticks([.5,.55,.6,.65,.7])
    middle.set_xlim(0,225)
    middle.set_xticks([0,100,200])
    right.axvline(0,color=INK,lw=1)
    for i,n in enumerate(names):
        r=by[n]
        a=float(r["score"])
        b=a+float(r["common_minus_modeled_score"])
        left.plot([a,b],[i,i],lw=2,c=SLATE,zorder=3)
        left.scatter([b],[i],s=48,edgecolor=SLATE,facecolor="white",lw=1.7,zorder=4)
        left.scatter([a],[i],s=38,c=JADE,zorder=5)
        t=int(cost[n]["handoff_4"])
        middle.barh(i,t,.43,color=BLUE,zorder=3)
        middle.text(t+6,i,str(t),va="center",fontsize=9.5)
        z=float(screen[n]["geomean_pct"])
        right.barh(i,z,.46,color=JADE if z>=0 else RED,zorder=3)
    fig.text(.177,.829,"●  Modeled latency",color=JADE,weight="bold")
    fig.text(.327,.829,"○  Equal 21-cycle handoff",color=SLATE,weight="bold")
    save(fig,"networks","The equal-time replay changes only handoff latency. IPC includes real queueing and changing demand timing. The shaded rows continue to five-fit evaluation.")


def age():
    rows=read(OUT/"distance.csv")
    cuts=read(OUT/"distance_cuts.csv")
    cap=max(int(r["max_age_loads"]) for r in cuts)
    hits={r["name"]:int(r["hits"]) for r in rows if r["arm"]=="neural" and int(r["slots"])==256}
    d={(r["name"],int(r["delay"])):r for r in cuts
       if r["arm"]=="neural" and int(r["slots"])==256 and int(r["max_age_loads"])==cap}
    fig=plt.figure(figsize=(12.8,6.35))
    header(fig,"A small fraction of tree lookups carries most of the opportunity",
           f"Entries older than {cap:,} retired loads, with 256 rows. Each tree uses a different size or permutation.")
    ax=fig.add_axes([.198,.195,.736,.544])
    samples=["tree","tree_confirm","branch_test","unseen_tree"]
    ax.set_yticks(range(len(samples)),[LABELS[k] for k in samples],fontsize=11)
    ax.set_ylim(3.5,-.5)
    ax.set_xlim(0,107)
    ax.set_xlabel("Share of all hits or distinct reachable loads (%)")
    ax.grid(axis="x",color=RULE,lw=.7,zorder=0)
    for i,name in enumerate(samples):
        x=d[name,21]
        assert x["older_hits_min"]==x["older_hits_max"]
        a=100*int(x["older_hits_min"])/hits[name]
        vals=[a]
        for j in (21,51):
            r=d[name,j]
            assert r["lost_reach_min"]==r["lost_reach_max"]
            vals.append(100*int(r["lost_reach_min"])/int(r["reach"]))
        for j,(v,c) in enumerate(zip(vals,[SLATE,JADE,BLUE])):
            ax.barh(i+(j-1)*.229,v,height=.184,color=c,zorder=2)
            ax.text(v+1.2,i+(j-1)*.229,f"{v:.1f}%",va="center",color=c,fontsize=10)
    fig.text(.19,.802,"■  Table hits",color=SLATE,weight="bold")
    fig.text(.38,.802,"■  Lost reach at 21 cycles",color=JADE,weight="bold")
    fig.text(.68,.802,"■  Lost reach at 51 cycles",color=BLUE,weight="bold")
    save(fig,"age","Replay before Gate A. A target is lost if every on-time path to it needs an old row. This diagnostic leaves the table contents unchanged.")


def runtime():
    data={(r["name"],r["arm"]):r for r in read(OUT/"effects.csv")}
    arms=[selected(),"gru","cross","mlp"]
    if (next(iter(LABELS)), "cnn") in data: arms.append("cnn")
    fig=plt.figure(figsize=(14.6,9.1))
    header(fig,"What changes when A runs beside Fast and B?",
           "Each row uses one fixed input and five training fits. The two IPC panels have different scales. Higher IPC and lower MAC counts are better.")
    names=list(LABELS)
    y=np.arange(len(names))
    for j,a in enumerate(arms):
        fig.text(.17+j*.155,.83,"●  "+SHORT[a],weight="bold",color=COLOR[a],fontsize=11)
    axes=[fig.add_axes([l,.127,w,.636]) for l,w in [(.185,.245),(.478,.21),(.746,.205)]]
    for i,(ax,variable,title) in enumerate(zip(axes,["ipc_vs_b_pct","ipc_vs_old_pct","macs_per_load"],
                                      ["IPC vs Fast+B","IPC vs previous A","System MACs per load"])):
        ax.set_title(title,pad=11)
        ax.set_ylim(len(names)-.52,-.62)
        ax.set_yticks(y)
        ax.set_yticklabels(list(LABELS.values()) if i==0 else [],fontsize=10)
        ax.grid(axis="x",color=RULE,linewidth=.7,zorder=0)
        ax.axhspan(len(names)-2.5,len(names)-.5,color=PALE,zorder=-1)
        for b in [3.5,5.5,8.5,10.5,12.5]:
            ax.axhline(b,lw=.9,color=RULE,zorder=0)
        ax.set_xlabel("Change (%)" if i<2 else "MACs / retired load")
        if i<2:
            ax.axvline(0,color=INK,lw=1.0,zorder=1)
        order=arms[1:] if i==1 else arms
        for j,a in enumerate(order):
            z=[float(data[n,a][variable]) for n in names]
            ypos=y+(j-(len(order)-1)/2)*.162
            ax.scatter(z,ypos,c=COLOR[a],s=21,zorder=4)
            if i<2:
                err=[float(data[n,a][variable+"_sd"]) for n in names]
                ax.errorbar(z,ypos,xerr=err,fmt="none",lw=1.05,alpha=.85,ecolor=COLOR[a],zorder=3)
        ax.margins(x=.08)
    save(fig,"runtime","Lines show ±1 sample SD over fits. The shaded rows are new instances of the list and tree programs. The MAC count includes both gates, A and B.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("plots",nargs="+",choices=["scheme","memory","networks","runtime","age"])
    for task in p.parse_args().plots:
        globals()[task]()
