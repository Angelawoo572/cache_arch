"""Hardware accounting and figures for the compact search experiments."""
import argparse
from statistics import geometric_mean
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from compact_live import OUT, PRIOR, METHODS, TREES, SEEDS, read, online, selected
from query_plots import plt, INK, MUTE, JADE, BLUE, RED, GOLD, RULE, LIGHT, PALE, GRAY, header, PURPLE
from retain_plots import LABELS

TITLES = {"mlp": "MLP", "cross": "Cross ×1", "cross2": "Cross ×2", "legacy": "Previous"}
COLORS = {"mlp": JADE, "cross": BLUE, "cross2": PURPLE, "legacy": MUTE}


def save(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def ledger():
    old, = [r for r in read(PRIOR / "hardware.csv") if int(r["chosen"])]
    base = int(old["joint_over_fast"])
    retained = ("shadow", "recent_and_node", "mapping_and_bounds", "walks", "control")
    networks = {r["kind"]:r for r in read(OUT / "rank_selected.csv")}
    rows = []
    for trial in read(OUT / "screen.csv"):
        k = trial["kind"]
        if k not in METHODS:
            continue
        net = networks[k]
        n = int(trial["banks"])
        # One 64-bit row, one 64-bit release time and one 16-bit index per write.
        # Per bank pointers, global timestamp and epoch, layout configuration.
        costs = {f:int(old[f]) for f in retained}
        costs.update(directory=int(trial["bytes"]), pending=n*(4*18+1),
                     bank_control=8+1+3, image=int(net["image_bytes"]),
                     scratch=int(net["state_bytes"]),
                     # Provision all four candidates and four signed logits.
                     offers=4*(7+8+1+1+4)+1)
        added = sum(costs.values())
        total = added + base
        rows.append(dict(arm=trial["arm"], kind=k, layout=trial["layout"], chosen=trial["chosen"],
                         **costs, added=added, joint_over_fast=base, total_over_fast=total,
                         saved=int(old["total_over_fast"])-total, publish_delay=2,
                         singleton=3, rank_formation=4, compare=3, next_field=2,
                         **{f:net[f] for f in ("parameters","macs_2","cycles_2","macs_3",
                                               "cycles_3","macs_4","cycles_4")}))
    online.write(OUT / "hardware.csv", rows)


def design():
    k, (b, n, p) = selected()
    hw, = [r for r in read(OUT/"hardware.csv") if int(r["chosen"])]
    fig = plt.figure(figsize=(14.5, 8.5))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,14.5), ylim=(0,8.5))
    ax.axis("off")
    def box(x,y,w,h,title,body,fc=GRAY,c=INK):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.1",
                                   facecolor=fc,edgecolor="none"))
        ax.text(x+.16, y+h-.34,title,color=c,size=12.3,weight="bold")
        ax.text(x+.16, y+h-.56,body,va="top",linespacing=1.4,size=10.6,color=INK)
    def edge(a,b,c,d,color=MUTE):
        ax.annotate("", xy=(c,d), xytext=(a,b),
                    arrowprops=dict(arrowstyle="-|>",lw=1.7,color=color,mutation_scale=13))
    ax.text(.52,7.95,"How A skips the top of a search tree",weight="bold",size=21)
    ax.text(.53,7.5,"A learns from past comparisons. Once it has a key, it can start below the root and follow real pointers from there.",size=12,color=MUTE)
    ax.text(.54,6.98,"LEARN FROM COMPLETED SEARCH STEPS",color=BLUE,size=10.7,weight="bold")
    box(.55,5.06,3.77,1.64,"Discover the operands","Track the persistent key and the\nchanging pivot. Confirm each pointer\nagainst the next node that retired.",PALE,BLUE)
    box(4.86,5.06,4.12,1.64,"Narrow the key range","Each comparison constrains the keys\nthat can visit this node. Round inward\nto cells that fit completely inside it.",PALE,BLUE)
    bits = " / ".join(str(b+i) for i in range(n))
    box(9.52,5.06,4.43,1.64,"Store a shortcut",
        f"Index {n} banks by {bits} key bits.\nEach 8-byte row saves a line, local range,\ndepth, source, validity and modular age.",PALE,BLUE)
    edge(4.33,5.88,4.83,5.88,BLUE)
    edge(8.99,5.88,9.49,5.88,BLUE)
    ax.text(.54,4.55,"START A LATER SEARCH",color=JADE,size=10.7,weight="bold")
    box(.55,2.27,3.06,1.98,"First comparison","Recover the actual key\nfrom its retired source.\nRead all banks in parallel\nand check the local ranges.",LIGHT,JADE)
    box(4.07,2.27,2.84,1.98,"Merge matches","Remove duplicate lines.\nSkip if none match.\nOne match launches\nafter three cycles.",LIGHT,JADE)
    box(7.37,2.27,3.15,1.98,"Rank distinct lines",
        f"{TITLES[k]} scores each candidate.\nTwo lines cost {hw['macs_2']} MACs,\n{hw['cycles_2']} compute cycles, four\nsetup cycles and any wait.",LIGHT,JADE)
    box(10.98,2.27,2.97,1.98,"Continue the walk","Read the pivot. Use the\nobserved field for that\ncomparison, fetch its\npointer and repeat.",LIGHT,JADE)
    for a in [3.62,6.92,10.53]:
        edge(a,3.30,a+.42,3.30,JADE)
    ax.plot([5.46,5.46,12.42],[2.26,1.87,1.87],color=JADE,lw=1.35)
    edge(12.42,1.87,12.42,2.24,JADE)
    ax.text(8.95,1.66,"Single match bypasses neural ranking",size=10,color=JADE,ha="center")
    box(.55,.32,13.4,1.01,"Shared resources",
        "Fast stays active. The temporal path, future-key path, subtree walk and B share the issue and translation machinery. B keeps its original weights.")
    save(fig,"design")

def tradeoff():
    screen = read(OUT/"screen.csv")
    rows = [r for r in read(OUT/"depth.csv") if r["group"]=="held_out"]
    legacy, = [r for r in rows if r["kind"]=="legacy"]
    k, _ = selected()
    shapes = {(r["bits"], r["banks"], r["precision"]) for r in screen if r["kind"]==k}
    compact = sorted([r for r in rows if r["kind"]==k and
                      (r["bits"],r["banks"],r["precision"]) in shapes],
                     key=lambda r: int(r["table_bytes"]))
    table = compact+[legacy]
    fig=plt.figure(figsize=(14.8,7.7))
    header(fig, "How much of the tree can a smaller directory skip?",
           "Three other tree sizes, using the same Fast search sequences. A miss contributes zero to levels skipped per search.")
    cols=[.048,.191,.343,.534,.722,.951]
    headers=["Directory","Index bits / sub-bits","Hit rate","Depth on hit","Levels per search","Depth ≥21"]
    for j, (x, h) in enumerate(zip(cols,headers)):
        fig.text(x,.766,h,ha="right" if j==5 else "left",size=10.4,color=MUTE,weight="bold")
    ax=fig.add_axes([0,0,1,1])
    ax.axis("off")
    ax.set(xlim=(0,1),ylim=(0,1))
    for i,r in enumerate(table):
        y=.694-.078*i
        best=int(r["chosen"])
        color=JADE if best else (MUTE if r==legacy else BLUE)
        if best:
            ax.add_patch(Rectangle((.04,y-.021),.923,.068,facecolor=LIGHT,edgecolor="none"))
        num=int(r["table_bytes"])/1024
        ax.text(cols[0],y,f"{num:g} KiB"+("   chosen" if best else ""),weight="bold",color=color,size=11.4)
        bits=int(r["bits"])
        end=bits+int(r["banks"])-1
        idx=f"{bits}–{end}   /   {r['precision']}" if bits else "Full interval"
        ax.text(cols[1],y,idx,size=11.2,color=INK)
        for col,key in enumerate(["hit_fraction","mean_depth","skipped_per_query"],2):
            value=float(r[key])
            largest=max(float(x[key]) for x in table)
            bar=value/largest*.105
            ax.add_patch(Rectangle((cols[col],y-.002),bar,.026,facecolor=color,edgecolor="none"))
            label=f"{value:.1%}" if col==2 else f"{value:.2f}"
            ax.text(cols[col]+bar+.008,y,label,color=INK,size=10.6)
        ax.text(cols[-1],y,f"{float(r['deep_fraction']):.2%}",ha="right",size=11,color=INK)
    fig.text(.046,.114,"Depth is the verified position of a selected node on the eventual path. The final column divides deep hits by all searches.",color=MUTE,size=10.3)
    fig.text(.046,.069,"Directory bytes exclude logic and buffers. These are replay diagnostics with five fits. IPC comes from separate gem5 executions.",color=MUTE,size=10.3)
    save(fig,"depth")

def outcomes():
    rows = {(r["group"],r["kind"]):r for r in read(OUT/"tree_results.csv")}
    order = [*TREES, "held_out"]
    names = [LABELS[t].replace("Tree  ","").replace("New tree  ","").strip() for t in TREES]
    names[0] += " *"
    names += ["Other three"]
    fig=plt.figure(figsize=(14,7.8))
    header(fig,"Does attention make the jump more useful?",
           "Full gem5 windows. Each point averages five paired IPC ratios. The directory and all other predictors stay the same across rankers.")
    for j,(base, title) in enumerate([("legacy","IPC vs the previous 32 KiB directory"),
                                       ("mlp","IPC vs MLP on the same 24 KiB directory")]):
        ax=fig.add_axes([.162+.454*j,.205,.337,.532])
        ax.set_title(title,fontsize=12)
        vals=[]
        kinds = METHODS if j==0 else METHODS[1:]
        for i, model in enumerate(kinds):
            val=np.array([float(rows[n,model]["ipc_vs_"+base+"_pct"]) for n in order])
            y=np.arange(len(order))+(i-(len(kinds)-1)*.5)*.215
            vals.extend(val)
            ax.scatter(val,y,s=51,c=COLORS[model],label=TITLES[model],zorder=4)
            ax.hlines(y,np.minimum(0,val),np.maximum(0,val),lw=2,color=COLORS[model],alpha=.35)
            for x,t in zip(val,y):
                ax.annotate(f"{x:+.3f}%" if j else f"{x:+.2f}%",(x,t),
                            xytext=(6 if x>=0 else -6,0),textcoords="offset points",
                            ha="left" if x>=0 else "right",va="center",fontsize=9.2,color=COLORS[model])
        lo, hi = min(0,min(vals)), max(0,max(vals))
        span = max(.01,hi-lo)
        ax.set(xlim=(lo-.29*span,hi+.29*span),ylim=(4.48,-.55))
        ax.axvline(0,color=MUTE,lw=.85)
        ax.axhspan(3.56,4.44,color=GRAY,zorder=-2)
        ax.set_yticks(np.arange(len(order)),names if not j else [""]*len(order))
        ax.spines[["left","bottom"]].set_visible(False)
        ax.set_xticks([])
        for i in range(3):
            ax.axhline(i+.5,color=RULE,lw=.8)
        if not j:
            fig.legend(*ax.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.101),
                       ncol=3,frameon=False,columnspacing=3)
    fig.text(.045,.056,"* The first tree was used in model selection. The other three vary the size and random seed. Cross ×2 uses two heads at the same total width.",
             fontsize=10.4,color=MUTE)
    save(fig,"trees")


def sections():
    groups = [
        ("Branching",["key_new2","key_new4","radix_base","radix4"]),
        ("Search tree",TREES),
        ("List",["walk_small","walk64","walk_test","unseen_walk","walk128","list","cold_test"]),
        ("Indirect",["index1","index2","csr","hash","bucket_test"]),
        ("Graph",["bc_kron20","bfs_kron20","bfs_urand20","cc_kron20","cc_urand20","pr_kron20","pr_urand20","sssp_kron20"]),
        ("Numerical",["spmv","stencil"]),
        ("Regular",["stride","mix_1","mix_4","mix_16","mix_64"])]
    labels = dict(LABELS)
    labels.update(key_new2="2-way, new keys",key_new4="4-way, new keys",
                  radix_base="4-way, route +0",radix4="4-way, route +32",
                  index1="Single index",index2="Double index",spmv="SpMV",stencil="Stencil",
                  tree="1,048,576 nodes *",branch_test="524,288 nodes",tree_confirm="786,432 nodes",
                  unseen_tree="393,216 nodes",stride="Stride",
                  bc_kron20="BC Kron",bfs_kron20="BFS Kron †",bfs_urand20="BFS Urand †",
                  cc_kron20="CC Kron",cc_urand20="CC Urand",pr_kron20="PageRank Kron",
                  pr_urand20="PageRank Urand",sssp_kron20="SSSP Kron")
    for v in [1,4,16,64]:
        labels[f"mix_{v}"]=f"Stream, work {v}"
    return groups, labels


def fmt(v):
    if not v:
        return "0.00%"
    if abs(v)<.005:
        return ("+" if v>0 else "−")+"<0.005%"
    return f"{v:+.2f}%".replace("-","−")


def suite():
    groups, labels = sections()
    rows = {r["group"]:r for r in read(OUT/"windows.csv")}
    summary = {r["group"]:r for r in read(OUT/"summary.csv")}
    assert {n for _,g in groups for n in g}==rows.keys(), rows.keys()
    all_inputs=summary["all"]
    fig=plt.figure(figsize=(14.2,17.5))
    ax=fig.add_axes([0,0,1,1])
    ax.axis("off")
    ax.set(xlim=(0,14.2),ylim=(0,17.5))
    ax.text(.48,16.93,"IPC with Fast, both indicators, A and B",size=22,weight="bold")
    ax.text(.5,16.54,"One policy on 35 inputs. Each row is the geometric mean of five full gem5 windows with independently fitted weights.",color=MUTE,size=11.9)
    def stat(x,title,v,base):
        ax.add_patch(FancyBboxPatch((x,15.23),4.22,.99,boxstyle="round,pad=.02,rounding_size=.08",
                                    edgecolor="none",facecolor=LIGHT if base=="fast" else PALE))
        ax.text(x+.19,15.89,title,color=MUTE,size=10.5)
        ax.text(x+.19,15.43,fmt(float(v[f"ipc_vs_{base}_pct"])),size=18.8,weight="bold",color=JADE if base=="fast" else BLUE)
    stat(.5,"All inputs   /   vs Fast",all_inputs,"fast")
    stat(4.99,"All inputs   /   vs NoPF",all_inputs,"nopf")
    stat(9.48,"Graph windows   /   vs Fast",summary["graph"],"fast")
    xs=[.51,1.98,5.02,6.14,7.25,10.37,11.84,13.59]
    for i,(x,h) in enumerate(zip(xs,["Family","Input","NoPF","Fast","Full","vs Fast","SD, pp","vs NoPF"])):
        ax.text(x,14.81,h,size=10.6,ha="left" if i<2 else "right",color=MUTE,weight="bold")
    # Plot log speedup with a common axis. Numbers preserve tiny changes.
    zero=8.03
    vals=[np.log2(1+float(r["ipc_vs_fast_pct"])/100) for r in rows.values()]
    scale=min(1.28/max(vals),.48/max(.01,-min(vals)))
    y=14.44
    for family,items in groups:
        ax.plot([.49,13.66],[y+.24,y+.24],color=RULE,lw=.9)
        ax.text(xs[0],y,family,weight="bold",size=10.4,color=BLUE)
        for name in items:
            r=rows[name]
            a=float(r["ipc_vs_fast_pct"])
            b=float(r["ipc_vs_nopf_pct"])
            color=JADE if a>0 else RED if a<0 else MUTE
            ax.text(xs[1],y,labels[name],size=10.25,color=INK)
            for j,k in enumerate(["nopf_ipc","fast_ipc","ipc"],2):
                ax.text(xs[j],y,f"{float(r[k]):.4f}",ha="right",size=10.1,weight="bold" if j==4 else "normal")
            ax.plot([zero,zero],[y-.055,y+.171],lw=.8,color=RULE)
            x=zero+np.log2(1+a/100)*scale
            ax.plot([zero,x],[y+.057]*2,color=color,lw=3.5,solid_capstyle="butt")
            ax.scatter(x,y+.057,s=15,c=color)
            for j,val,fg in [(5,fmt(a),color),(6,f"{float(r['sd_vs_fast_pp']):.3f}",MUTE),(7,fmt(b),INK)]:
                ax.text(xs[j],y,val,ha="right",color=fg,size=10.3,weight="bold" if j==5 else "normal")
            y-=.351
        y-=.08
    for i,s in enumerate(["Fast runs Stride + SPP. NoPF disables prefetching. Bars show the log₂ IPC ratio to Fast. SD is the sample standard deviation over five fits.",
                          "* Development tree. Related inputs share code. Each input contributes equally, regardless of window length.",
                          "† BFS control runs match on ordered load PCs and byte addresses, with differences in the return-value hashes. All simulations use live data."]):
        ax.text(.51,.99-i*.31,s,size=10.15,color=MUTE)
    save(fig,"ipc")

def wait_chart():
    kind,_=selected()
    rows=[r for r in read(OUT/"wait_depth.csv") if r["kind"]==kind and int(r["depth"])>=0]
    rows.sort(key=lambda r:int(r["depth"]))
    groups={r["status"]:r for r in read(OUT/"wait_outcome.csv") if r["kind"]==kind}
    total=sum(float(r["saved"]) for r in groups.values())
    fig=plt.figure(figsize=(14,8.45))
    header(fig,"Why can IPC rise when fewer loads are timely?",
           "New subtree design vs the previous 32 KiB directory on three other tree sizes. Counts sum the three windows and average five fits.")
    depths=np.array([int(r["depth"]) for r in rows])
    for i,(field,unit) in enumerate([("net","Net timely pivot loads"),("saved","Fewer pending cycles at ROB head, thousands")]):
        ax=fig.add_axes([.091,.539-i*.327,.395,.205])
        ax.set_title(unit,pad=10)
        values=np.array([float(r[field]) for r in rows])/(1000 if i else 1)
        ax.axvspan(20.5,max(depths)+.5,color=PALE,zorder=0)
        ax.bar(depths,values,width=.87,color=np.where(values>=0,JADE,RED))
        ax.set_xlim(-1,max(depths)+1)
        ax.axhline(0,lw=.8,color=MUTE)
        ax.set_xticks([0,10,21,30,40])
        ax.axvline(20.5,ls="--",color=BLUE,lw=.85)
        ax.spines[["bottom","left"]].set_visible(False)
        if i:
            ax.set_xlabel("Observed pivot depth")
        else:
            ax.text(32,.84,"Depth 21+",color=BLUE,fontsize=10,transform=ax.get_xaxis_transform())
    ax=fig.add_axes([.552,.186,.409,.60])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ax.text(.01,.97,"Where did the wait change?",weight="bold",size=13)
    ax.text(.01,.89,"All committed loads",color=MUTE,size=10.5)
    ax.text(.96,.89,"Cycles saved",color=MUTE,size=10.5,ha="right")
    amounts=[float(groups[s]["saved"]) for s in ("gained","lost","neither","both","other")]+[total]
    for i,(title,z) in enumerate(zip(["Newly timely","Lost timely","Neither timely","Timely in both","Outside NoPF misses","Total"],amounts)):
        y=.785-i*.122
        if i==5:
            ax.plot([.01,.97],[y+.088]*2,color=RULE,lw=1)
        color=JADE if z>0 else RED if z<0 else MUTE
        ax.text(.01,y,title,va="center",weight="bold" if i==5 else "normal",size=10.9)
        ax.plot([.547,.547],[y-.039,y+.039],color=RULE,lw=1)
        ax.plot([.547,.547+.2*z/max(amounts)],[y,y],color=color,lw=9,solid_capstyle="butt")
        ax.text(.969,y,f"{z/1000:+.1f}k" if z else "0",ha="right",size=11.7,color=color,va="center",weight="bold")
    ax.text(.01,.033,"Newly timely and lost loads carry different amounts of wait.",fontsize=10.15,color=MUTE)
    fig.text(.045,.067,"Pivot depth comes from matched Fast comparisons. The table includes nonpivot loads. These paired changes describe where execution time moved.",size=10,color=MUTE)
    save(fig,"wait")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=["design", "trees", "all"])
    opt=parser.parse_args()
    ledger()
    design()
    tradeoff()
    if opt.stage!="design":
        outcomes()
        wait_chart()
    if opt.stage=="all":
        suite()
