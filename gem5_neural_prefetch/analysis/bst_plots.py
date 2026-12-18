"""Make figures and a storage ledger from the matched runs."""
import argparse
from statistics import mean,geometric_mean
from matplotlib.patches import FancyBboxPatch
import numpy as np
from bst_capture import OUT, TREES, SEEDS, online
from query_runs import read,OUT as Q
from query_plots import plt,INK,MUTE,JADE,BLUE,RED,GOLD,RULE,LIGHT,PALE,GRAY,header,PURPLE

NAMES=["1,048,576","524,288","786,432","393,216"]


def save(fig,name,caption):
    fig.text(.045,.032,caption,fontsize=9.4,color=MUTE)
    fig.savefig(OUT/(name+".png"),dpi=155,facecolor="white")
    plt.close(fig)


def architecture():
    fig=plt.figure(figsize=(14.2,8.15))
    header(fig,"How A gets a head start on a search tree",
           "An example with integer keys. The detector sees register operands and returned words in retirement order. No tree layout enters the predictor.")
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,14.2),ylim=(0,8.15))
    ax.axis("off")
    def box(x,y,w,h,title,lines,fc,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.10",
                                    facecolor=fc,edgecolor="none"))
        ax.text(x+.17,y+h-.35,title,fontsize=12.2,weight="bold",color=c)
        ax.text(x+.17,y+h-.57,lines,va="top",fontsize=10.6,color=INK,linespacing=1.4)
    def arrow(x,y,x2,y2,c):
        ax.annotate("",xy=(x2,y2),xytext=(x,y),
                    arrowprops=dict(arrowstyle="-|>",lw=1.5,mutation_scale=13,color=c))
    ax.text(.59,6.56,"1     LEARN FROM EXECUTED SEARCHES",weight="bold",color=BLUE,fontsize=10.6)
    box(.59,4.64,3.95,1.63,"Find a query register",
        "A register value persists while the CPU\ncompares it with scalars loaded from\ndifferent nodes.",PALE,BLUE)
    box(5.06,4.64,4.02,1.63,"Verify a pointer field",
        "Find which word in the current line points\nto the next visited node. Learn the field\nused for each comparison outcome.",PALE,BLUE)
    box(9.61,4.64,3.96,1.63,"Train a small MLP offline",
        "Rank visited nodes by their value for\nthe next query in the same bucket.\nUse frozen weights online.",PALE,BLUE)
    for x in (4.55,9.09):arrow(x,5.43,x+.48,5.43,BLUE)
    box(.59,3.17,12.98,1.05,"Temporal memory   /   one scored entry per bucket",
        "A previous key of 48 went below 60, above 20 and below 50. The stored entry maps keys 21 through 49 to a verified subtree line.",GRAY,INK)
    arrow(11.6,4.62,11.6,4.25,BLUE)
    ax.text(.59,2.73,"2     USE THE NEXT REAL KEY",weight="bold",color=JADE,fontsize=10.6)
    box(.59,.73,3.95,1.7,"Start at the first comparison",
        "Read the new key from the committed\noperands. A key of 39 can match the\nsaved interval in its bucket.",LIGHT,JADE)
    box(5.06,.73,4.02,1.7,"Jump to the remembered line",
        "Use the saved address after checking\nthe interval. Read the real pivot at the\nlearned offset through the cache port.",LIGHT,JADE)
    box(9.61,.73,3.96,1.7,"Follow the chosen field",
        "Compare key and pivot. Read the\nselected word. Its value supplies the\nnext address up to the walk limit.",LIGHT,JADE)
    for x in (4.55,9.09):arrow(x,1.56,x+.48,1.56,JADE)
    arrow(7.04,3.16,7.04,2.46,JADE)
    save(fig,"design","The MLP chooses what to remember. The online comparison chooses which pointer to read. A and B keep separate prediction logic and share inference, translation and issue.")


def evidence():
    records={(r["name"],r["source"]):r for r in read(OUT/"availability.csv")}
    controls={(r["name"],r["source"]):r for r in read(OUT/"perturb.csv")}
    fig=plt.figure(figsize=(14.2,7.1))
    header(fig,"When is the query available?",
           "Fast runs on four binary search trees. Group loads by the producer of the query operand in the actual comparison.")
    ax=fig.add_axes([.144,.253,.313,.445])
    ax.set_title("Median lead to target issue   /   cycles")
    y=np.arange(4)
    for j,(src,c,label) in enumerate([("register",BLUE,"Register producer"),("load",JADE,"Load producer")]):
        v=[float(records[n,src]["first_compare_median_lead"]) for n in TREES]
        bars=ax.barh(y+(j-.5)*.38,v,height=.33,color=c,zorder=3)
        ax.bar_label(bars,padding=4,color=c)
        fig.text(.122+.162*j,.794,"■ "+label,color=c,weight="bold",fontsize=10.5)
    ax.set_yticks(y,NAMES)
    ax.set_xlim(0,1475)
    ax.invert_yaxis()
    ax.set_ylabel("Nodes")
    ax.grid(axis="x",color=RULE)
    ax=fig.add_axes([.615,.253,.323,.445])
    ax.set_title("Ideal timely reach   /   percent of residual pivots")
    for j,(k,c,label) in enumerate([("writer_wb",PURPLE,"Writer WB"),("first_compare",JADE,"First compare"),("parent_compare",RED,"Parent compare")]):
        v=[]
        for name in TREES:
            r=[records[name,tag] for tag in ("register","load")]
            v.append(100*sum(int(t[k+"_timely"]) for t in r)/sum(int(t["timed"]) for t in r))
        bars=ax.barh(y+(j-1)*.262,v,height=.224,color=c,zorder=3)
        ax.bar_label(bars,labels=[f"{a:.2f}%" for a in v],color=c,padding=3,fontsize=9.3)
        fig.text([.58,.698,.827][j],.794,"■ "+label,color=c,weight="bold",fontsize=10.2)
    ax.set_yticks(y,NAMES)
    ax.set_xlim(0,119)
    ax.invert_yaxis()
    ax.grid(axis="x",color=RULE)
    ax.set_xticks([0,25,50,75,100])
    assert all(float(r["median_wb_to_compare"])==3 for r in controls.values())
    fig.text(.045,.125,"Key writeback preceded retirement of the first comparison by a median of three cycles. The parent comparison left a median of one cycle to the next issue.",color=INK)
    fig.text(.045,.081,"The ideal test assumes the target address is already known and charges the measured load service. The register alone supplies no such address.",color=MUTE)
    save(fig,"availability","Residual pivots are node scalars missed under NoPF and unresolved by Fast and Fast+B. These are timing bounds on Fast traces, separate from measured end-to-end speedup.")


def ledger():
    old=next(r for r in read(Q/"hardware.csv") if r["kind"]=="mlp")
    gate=next(r for r in read(Q/"unique.csv") if int(r["chosen"]))
    base=int(old["total_over_fast"])-int(old["gate_image"])-int(old["gate_state"])+int(gate["image_bytes"])+int(gate["scratch_bytes"])
    out=[]
    for p in read(OUT/"screen.csv"):
        if not int(p["rows"]):continue
        size=int(p["rows"])
        net=next(r for r in read(OUT/"selected.csv") if int(r["rows"])==size)
        h=int(net["width"])
        # Full sequence tags and timestamps. Logical tags index the shadow.
        costs=dict(shadow=64*17,recent_and_node=7*28+17+8+4,
                   mapping_and_bounds=8+16+3*8+3*4,intervals=size*32,
                   pending=8*56+3,walks=int(p["slots"])*57,
                   control=7*4+2*8+4,network=h*9+4,scratch=3+5*h+4)
        added=sum(costs.values())
        out.append(dict(arm=p["arm"],chosen=p["chosen"],rows=size,hidden=h,**costs,added=added,
                        joint_over_fast=base,total_over_fast=added+base,
                        macs=net["macs"],score_cycles=net["cycles"],write_cycles=net["write_cycles"],
                        lookup=3,compare=3,next_field=2))
    online.write(OUT/"hardware.csv",out)

def selection():
    screen={r["arm"]:r for r in read(OUT/"screen.csv")}
    sel=next(r for r in screen.values() if int(r["chosen"]))
    fig=plt.figure(figsize=(14.2,7.0))
    header(fig,"Where should the next search start?",
           "Original tree, first million instructions of the measured window. IPC changes vs revised Gate A + MLP with the comparison extension disabled.")
    fast={int(r["rows"]):r for r in screen.values() if int(r["depth"])==4 and int(r["slots"])==4 and int(r["minimum"])==1}
    left=sorted(fast)
    right=[0,1,2,4,8,16]
    for panel,labels in enumerate([left,right]):
        ax=fig.add_axes([.097+.479*panel,.258,.354,.434])
        ax.set_title("Storage   /   four more links" if panel==0 else "Traversal   /   selected replay capacity")
        rows=[fast[j] for j in labels] if panel==0 else [screen["extra"+str(j)] for j in labels]
        v=[float(r["ipc_pct"]) for r in rows]
        x=np.arange(len(labels))
        c=BLUE if not panel else JADE
        ax.plot(x,v,marker="o",lw=2.2,color=c,zorder=3,markersize=7)
        for j,r in enumerate(rows):
            fits=[(float(r["ratio_"+str(s)])-1)*100 for s in SEEDS]
            ax.scatter(j+np.linspace(-.085,.085,len(fits)),fits,s=16,color=c,alpha=.55,zorder=4)
            ax.text(j,max(fits)+(.16 if v[j]<0 else .08),f"{v[j]:+.2f}%",ha="center",fontsize=9.5,weight="bold",color=c)
        ax.set_xticks(x,[str(k) for k in labels])
        ax.axhline(0,color=MUTE,lw=1.1)
        ax.grid(axis="y",color=RULE)
        ax.set_xlabel("Interval entries" if not panel else "Additional links after the jump")
        ax.set_ylabel("IPC change (%)")
        ax.set_xlim(-.45,len(labels)-.55)
        ax.set_ylim(top=ax.get_ylim()[1]+.24)
    fig.text(.045,.135,f"Selected     {sel['rows']} entries     ·     {sel['depth']} additional links     ·     {sel['slots']} concurrent searches     ·     {float(sel['ipc_pct']):+.3f}% IPC",color=INK,weight="bold",fontsize=11.5)
    fig.text(.045,.084,f"Reference from the root, with no interval memory and up to 16 links     {float(screen['from_root']['ipc_pct']):+.3f}% IPC",color=MUTE)
    save(fig,"selection","Dots show individual initializations. Lines are geometric means across five paired fits. Only the original tree is used for selection.")


def performance():
    r={(d["group"],d["arm"]):d for d in read(OUT/"results.csv")}
    fig=plt.figure(figsize=(14.6,7.45))
    header(fig,"Does a remembered subtree reduce CPU execution time?",
           "Each run retains Fast, the revised Gate A and MLP, and the original B. The three interventions change which query sources can launch the new walk.")
    for i,(key,title) in enumerate([("ipc_vs_joint_pct","IPC change vs no comparison walk (%)"),
                                    ("net","Net additional timely loads per fit")]):
        ax=fig.add_axes([.138+i*.478,.236,.316,.484])
        ax.set_title(title,fontsize=11.8)
        y=np.arange(4)
        low=high=0
        for j,(arm,label,c) in enumerate([("cmp_register","Register only",BLUE),
                                           ("cmp_memory","Load only",PURPLE),
                                           ("cmp_all","Both sources",JADE)]):
            v=[float(r[n,arm][key]) for n in TREES]
            bars=ax.barh(y+(j-1)*.272,v,height=.237,color=c,zorder=3)
            low=min(low,min(v));high=max(high,max(v))
            ax.bar_label(bars,labels=[(f"{x:+.2f}" if i==0 else f"{x:+,.0f}") for x in v],
                        padding=3,color=c,fontsize=9.2)
            if not i:fig.text([.135,.314,.465][j],.797,"■ "+label,color=c,weight="bold")
        ax.set_yticks(y,[NAMES[0]+"  *",*NAMES[1:]],fontsize=9.8)
        ax.invert_yaxis()
        ax.set_xlim(low-(high-low)*(.24 if low<0 else .015),high+(high-low)*.29)
        ax.axvline(0,lw=1,color=MUTE)
        ax.grid(axis="x",color=RULE)
    x=r["held_out","cmp_all"]
    fig.text(.045,.124,f"Other three trees     {float(x['ipc_vs_joint_pct']):+.3f}% IPC     ·     {int(x['wins'])} / {int(x['pairs'])} faster     ·     {int(round(float(x['cycles_saved']))):+,} execution cycles saved per fit     ·     {float(x['dram_vs_joint_pct']):+.2f}% DRAM bytes per instruction",fontsize=10.8,weight="bold")
    fig.text(.045,.078,"* Original tree used for fitting and selection. The three other inputs vary sizes and seeds of this program. Each bar summarizes five initializations.",color=MUTE)
    save(fig,"live","Each intervention retains the same online learning and memory costs. Disabling launches from a source can change execution timing, so the separate effects need not add up.")


def retirement():
    r = next(d for d in read(OUT / "transfer.csv") if d["group"] == "trees")
    records = [d for d in read(OUT / "transfer_live.csv") if d["name"] in TREES]
    aligned = sum(float(d["pending_saved"]) == float(d["cycles_saved"]) for d in records)
    assert len(records) == len(TREES) * len(SEEDS)
    fig = plt.figure(figsize=(14.3, 7.6))
    header(fig, "Where did the processor spend fewer cycles?",
           "Four binary search trees. Each bar adds the change in ROB-head wait for one group of matched loads after enabling comparison walks.")
    ax = fig.add_axes([.107, .31, .833, .43])
    groups = ["gained", "lost", "neither", "both", "outside"]
    labels = ["Newly timely", "No longer\ntimely", "Neither\ntimely",
              "Both timely", "Outside NoPF\nmisses", "Total wait\nsaved", "CPU cycles\nsaved"]
    steps = [float(r[k + "_pending_saved"]) / 1000 for k in groups]
    total = float(r["pending_saved"]) / 1000
    elapsed = float(r["cycles_saved"]) / 1000
    assert abs(sum(steps) - total) < 1e-6
    v = 0
    for i, amount in enumerate(steps + [total, elapsed]):
        start = v if i < len(steps) else 0
        v = start + amount
        color = [JADE, RED, JADE, MUTE, JADE, BLUE, INK][i]
        ax.bar(i, amount, width=.66, bottom=start, color=color, zorder=3)
        if not amount:
            ax.hlines(v, i-.33, i+.33, color=color, lw=3, zorder=4)
        if i < len(steps):
            ax.plot([i+.33, i+.67], [v, v], color=MUTE, lw=1.2, linestyle="--")
        value = f"{amount:+,.1f}" if amount and i < len(steps) else f"{amount:,.1f}"
        ax.text(i, max(start, v) + total*.044, value.replace("-", "−"), color=color,
                ha="center", weight="bold", fontsize=11.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.63, len(labels)-.37)
    ax.set_ylim(0, 1.18 * max(elapsed, total))
    ax.set_ylabel("Thousands of cycles per fit")
    ax.grid(axis="y", color=RULE)
    fig.text(.045, .151, f"ROB-head wait and elapsed CPU time fell by the same amount in {aligned} of {len(records)} paired executions.",
             fontsize=12.5, color=INK, weight="bold")
    fig.text(.045, .095, "The first four groups partition loads that missed without prefetching. The fifth contains all other loads. The last two bars are independent totals.", color=MUTE)
    save(fig, "retirement", "A positive bar means fewer cycles with no retirement while the head load was waiting for data. Counts sum four inputs and average five fits.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("charts",nargs="*",default=["architecture","evidence","selection","ledger","performance","retirement"])
    for k in parser.parse_args().charts:
        {"architecture":architecture,"evidence":evidence,"selection":selection,
         "ledger":ledger,"performance":performance,"retirement":retirement}[k]()
