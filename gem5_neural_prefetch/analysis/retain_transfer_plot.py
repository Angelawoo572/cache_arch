"""Separate each program's total speedup from the marginal effect of A."""
import numpy as np
from retain_plots import OUT, plt, read, header, save, INK, JADE, BLUE, RED, MUTE, RULE, SLATE

PURPLE="#7551A7"


def draw():
    data={(r["name"],r["arm"]):r for r in read(OUT/"transfer_effects.csv")}
    index={(r["level"],r["arm"]):r for r in read(OUT/"transfer_levels.csv") if r["name"]=="index2"}
    names=["index1","index2","unseen_tree","radix4","radix_base"]
    labels=["X[I[i]]","X[J[I[i]]]","Binary search tree","Trie   route +32 B","Trie   route +0 B"]
    fig=plt.figure(figsize=(13.6,8.35))
    header(fig,"Where does another level of indirection cost time?",
           "Measured gem5 windows. All neural results average five fits. Each comparison uses the same workload binary and instruction count.")
    left=fig.add_axes([.178,.503,.275,.25])
    right=fig.add_axes([.647,.503,.292,.25])
    for ax in (left,right):
        ax.grid(axis="x",color=RULE,lw=.7)
        ax.axvline(0,color=INK,lw=1,zorder=2)
        ax.set_ylim(4.5,-.5)
        ax.set_yticks(range(len(names)),labels)
    left.set_title("Fast+B vs Fast  ·  IPC change (%)")
    right.set_title("Adding A to Fast+B  ·  IPC change (%)")
    z=[float(data[n,"b_only"]["ipc_vs_fast_pct"]) for n in names]
    left.barh(range(len(names)),z,height=.53,color=[JADE if v>=0 else RED for v in z],zorder=3)
    left.set_xlim(min(-1.2,min(z)*1.15),max(z)*1.31)
    for i,v in enumerate(z):
        left.text(max(0,v)+.45,i,f"{v:+.2f}",va="center",fontsize=10,weight="bold")
    methods=[("gru","GRU",BLUE),("cross","Cross-attention",RED),("gnn","GNN",JADE),("lstm","LSTM",PURPLE)]
    for j,(a,label,c) in enumerate(methods):
        fig.text([.55,.632,.789,.865][j],.823,"● "+label,color=c,weight="bold")
        x=[float(data[n,a]["ipc_vs_b_pct"]) for n in names]
        err=[float(data[n,a]["ipc_vs_b_pct_sd"]) for n in names]
        right.errorbar(x,np.arange(5)+(j-1.5)*.176,xerr=err,color=c,fmt="o",ms=4.6,lw=1,zorder=4)
    for panel,(key,title) in enumerate([("timely","Timely loads among NoPF misses  ·  thousands"),
                                        ("pending","ROB-head pending time  ·  million cycles")]):
        ax=fig.add_axes([.096+panel*.47,.139,.362,.222])
        ax.set_title(title,fontsize=11)
        for j,(a,label,color) in enumerate([("fast","Fast",SLATE),("b_only","Fast+B",JADE)]):
            vals=[float(index[l,a][key])/(1e3 if panel==0 else 1e6) for l in "IJX"]
            bars=ax.bar(np.arange(3)+(j-.5)*.34,vals,width=.32,color=color,zorder=3)
            ax.bar_label(bars,labels=[f"{v:.2f}" for v in vals],color=color,padding=3,fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.21)
        ax.set_yticks([])
        ax.set_xticks(range(3),["I[i]","J[I[i]]","X[J[I[i]]]"])
    fig.text(.094,.423,"DOUBLE INDEX",weight="bold")
    fig.text(.249,.423,"■ Fast",weight="bold",color=SLATE)
    fig.text(.319,.423,"■ Fast+B",weight="bold",color=JADE)
    save(fig,"transfer","Right panel shows ±1 sample SD over fits. The two trie layouts run the same query stream. ROB wait measures blocking under that execution.")


if __name__=="__main__":
    draw()
