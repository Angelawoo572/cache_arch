"""Plot the pointer opportunity and measured costs from matched gem5 runs."""
import argparse
import numpy as np
from group_trials import read
from relay_inputs import OUT
from relay_trials import chosen
from path_results import plt, INK, MUTE, RULE, JADE, RED, BLUE, header

LABELS = {"list":"First walk", "cold_test":"New first walk", "tree":"Tree",
          "branch_test":"New tree", "hash":"Hash", "bucket_test":"Deeper hash",
          "walk64":"List 65,536", "walk_test":"List 98,304", "walk128":"List 131,072",
          "walk_small":"List 24,576", "csr":"CSR gather", "stride":"Stride"}


def save(fig,stem,caption):
    fig.text(.045,.038,caption,size=9.5,color=MUTE)
    fig.savefig(OUT/(stem+".png"),dpi=155,facecolor="white")
    plt.close(fig)


def opportunity():
    d={r["name"]:r for r in read(OUT/"link_opportunity.csv")}
    paths=read(OUT/"link_paths.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(13.4,6.6))
    fig.subplots_adjust(left=.137,right=.957,top=.72,bottom=.195,wspace=.29)
    header(fig,"Where does a saved path run out of evidence?",
           "Fast trace replay   /   Focus on NoPF misses that Fast missed or served late and Fast + B did not serve on time.")
    names=["list","tree","branch_test","hash","bucket_test","walk_test","csr"]
    y=np.arange(len(names))
    left=np.zeros(len(names))
    for key,label,color in [("first_residual","First source visit",RED),
                             ("repeat_residual","Repeated source",JADE),
                             (None,"No pointer match",RULE)]:
        v=np.array([100*int(d[n][key])/int(d[n]["residual"]) for n in names]) if key else 100-left
        a.barh(y,v,.59,left=left,color=color,label=label)
        for i,x in enumerate(v):
            if x>=16:
                a.text(left[i]+x/2,i,f"{x:.0f}%",color="white" if key else INK,
                       va="center",ha="center",weight="bold")
        left+=v
    a.set_yticks(y,[LABELS[n] for n in names])
    a.set(xlim=(0,100),ylim=(len(y)-.5,-.5),xlabel="Share of remaining misses (%)")
    a.set_title("A    Was the preceding node seen before?")
    fig.legend(*a.get_legend_handles_labels(),ncol=3,loc="upper left",
               bbox_to_anchor=(.129,.852),frameon=False,fontsize=9.5)
    b.set_axisbelow(True)
    b.grid(axis="y",color=RULE)
    for n,color,marker in [("walk_test",JADE,"o"),("tree",BLUE,"D"),("branch_test",RED,"^")]:
        rows=[r for r in paths if r["name"]==n]
        v=[100*int(r["same_visible_residual"])/int(r["visible_residual"])
           if int(r["visible_residual"]) else np.nan for r in rows]
        b.plot(range(1,9),v,marker=marker,lw=2.1,color=color,label=LABELS[n])
    b.set_title("B    Does the last path still point to the right line?")
    b.set(xlim=(.7,8.3),ylim=(0,108),xlabel="Successor position",ylabel="Correct address (%)")
    b.set_xticks(range(1,9))
    b.legend(loc="center right",frameon=False)
    save(fig,"opportunity","A   First visit within the measured window.     B   Only queries with a fully retired earlier path and a remaining target. Unlimited history.")


def architecture(policy):
    from matplotlib.patches import FancyBboxPatch
    fig=plt.figure(figsize=(14.6,8))
    a=fig.add_axes([.045,.09,.91,.75])
    a.set(xlim=(0,100),ylim=(0,100))
    a.axis("off")
    header(fig,"A can remember a path or follow a returned word",
           "Both start at an L1 demand miss. Retired loads update the tables. Inference uses fixed integer weights.")
    def box(x,y,w,title,lines,color):
        a.add_patch(FancyBboxPatch((x+.2,y),w-.4,18,boxstyle="round,pad=.10,rounding_size=1.1",
                                   linewidth=1,edgecolor=color,facecolor=color+"09"))
        a.text(x+1.35,y+12.9,title,color=color,weight="bold",size=11.6,va="center")
        a.text(x+1.35,y+6,lines,va="center",linespacing=1.31,size=10)
    def arrow(x,y,u,v,c):
        a.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.4,mutation_scale=12))
    def band(y,txt,c):
        a.text(0,y+21,txt,weight="bold",color=c,size=11)
        for x,u in [(26,30),(60,64)]:
            arrow(x,y+9,u,y+9,c)
    band(74,"01    At the miss, predict addresses from an earlier traversal",BLUE)
    box(0,74,26,"Path memory","256 entries indexed by\nPC tag and node address",BLUE)
    box(30,74,30,"Gate A and hop scorer","6 → 2 → 1 gate on a path hit\n14 → 2 → 1 score for each hop",BLUE)
    box(64,74,36,"Jump to known nodes","Propose up to four successors, #2 to #5.\nOnly the farthest decoded hop can extend.",BLUE)
    band(43,"02    In parallel, learn where a pointer lives across different nodes",JADE)
    box(0,43,26,"Field history","16 entries indexed by\nPC tag and byte offset",JADE)
    single=policy in ("single","single_hot")
    hot=policy in ("hot","single_hot")
    first="Skip ambiguous histories." if single else "Score up to two fields."
    box(30,43,30,"Field scorer",first+"\n8 → 2 → 1 MLP per field",JADE)
    box(64,43,36,"Read the actual line on return","Ordinary miss → one step. A prior jump\ncan start up to 16 single-pointer steps.",JADE)
    a.text(0,33,"03    Run alongside Fast and B",weight="bold",color=INK,size=11)
    arrow(60,21,64,21,INK)
    arrow(83,43,83,30,INK)
    a.plot([99.8,101.3,101.3,94],[83,83,35,35],color=BLUE,lw=1.3,clip_on=False)
    arrow(94,35,94,30,BLUE)
    box(0,12,26,"Fast stays on","Stride + SPP run\non their own requests.",INK)
    box(30,12,30,"B stays unchanged","Gate B and cross-attention\nOne producer, up to two consumers",INK)
    box(64,12,36,"Shared ML issuer","Check translations and duplicates.\nEight output slots send to L2.",INK)
    a.text(0,3,"Admission on an ordinary return",size=10.6,weight="bold",color=JADE)
    a.text(27,3,"Cancel on a DTLB miss. An early jump still gets the full translation." if hot
           else "Allow the ordinary translation delay on both hits and misses.",size=10.6,color=INK)
    save(fig,"architecture","The two A paths can act independently. Only the path through an older node address requires a Gate A grant. A and B share 32 MAC lanes.")


def runtime(follow=False):
    from relay_admission import selected
    arm=selected() if follow else chosen()
    data={(r["name"],r["arm"]):r for r in read(OUT/("admission_effects.csv" if follow else "effects.csv"))}
    fig,axs=plt.subplots(1,3,figsize=(14.2,7.7),sharey=True)
    fig.subplots_adjust(left=.151,right=.97,top=.77,bottom=.156,wspace=.17)
    header(fig,"What does reading the returning line change?",
           "Full gem5 execution   /   One frozen policy across twelve inputs. Points are means and bars show one sample SD over five fits.")
    y=np.arange(len(LABELS))
    for j,(ax,key,title,xlabel) in enumerate(zip(axs,["ipc_vs_b_pct","ipc_vs_old_pct","dram_vs_old_pct"],
            ["A    IPC vs Fast + B","B    IPC vs previous A","C    DRAM vs previous A"],
            ["Percent","Percent","Bytes per 1,000 instructions (%)"])):
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=RULE,lw=.8)
        ax.axvline(0,color=MUTE,lw=1)
        ax.set_yticks(y,list(LABELS.values()))
        ax.set_ylim(len(y)-.45,-.65)
        for z in (1.5,3.5,5.5,9.5):
            ax.axhline(z,color=RULE,lw=1.4)
        for policy,offset,label,c,marker in [("path_time",-.13,"Previous A",BLUE,"D"),
                                             (arm,.13 if j==0 else 0,"New A",JADE,"o")]:
            if j>0 and policy!=arm:
                continue
            group=[data[n,policy] for n in LABELS]
            vals=np.array([float(r[key]) if r[key] else np.nan for r in group])
            sd=np.array([float(r[key+"_sd"] or 0) for r in group])
            ok=np.isfinite(vals)
            ax.errorbar(vals[ok], y[ok]+offset, xerr=sd[ok], color=c, fmt=marker,
                        markersize=5, capsize=2.5, lw=1.5, label=label)
            for i in np.flatnonzero(~ok):
                ax.text(.54,i,"Zero baseline",va="center",fontsize=8.5,
                        color=MUTE,transform=ax.get_yaxis_transform())
        ax.set_xlabel(xlabel)
        ax.margins(x=.1)
        ax.locator_params(axis="x",nbins=5)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper right",ncol=2,frameon=False,
               bbox_to_anchor=(.965,.859))
    save(fig,"admission" if follow else "runtime","Both designs retain Fast and the same B model. A negative value in C means fewer DRAM bytes. The first two walks do not repeat in the measurement window.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--opportunity-only",action="store_true")
    parser.add_argument("--follow",action="store_true")
    a=parser.parse_args()
    opportunity()
    if not a.opportunity_only:
        runtime(a.follow)
        from relay_admission import selected
        architecture(selected() if a.follow else "both")
