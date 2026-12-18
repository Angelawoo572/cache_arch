"""How much can a key-aware selector use at a parent miss?"""
from retain_plots import plt, read, OUT, INK, BLUE, JADE, MUTE, RULE, header, save
import numpy as np


def main():
    row,=[r for r in read(OUT/"forks.csv") if r["name"]=="radix4" and r["group"]=="residual"]
    fig=plt.figure(figsize=(13.4,6.15))
    header(fig,"Knowing the branch still leaves an address and a deadline",
           "Four-way trie with the first load at byte 32. Give the selector the current key, traversal depth and layout for free.")
    ax=fig.add_axes([.197,.222,.285,.485])
    keys=["residual_loads","line","key_correct_pointer_ready_at_miss","ready_timely_0","ready_timely_49"]
    labels=["Residual loads","Linked by cache line","Prior pointer and key ready","Timely, zero extra delay","Timely, 49-cycle delay"]
    vals=[int(row[k]) for k in keys]
    ax.set_title("Unbounded history")
    bars=ax.barh(np.arange(len(vals)),vals,.57,color=[MUTE,BLUE,BLUE,JADE,JADE])
    ax.set_yticks(np.arange(len(vals)),labels,fontsize=10)
    ax.set_ylim(4.5,-.5)
    ax.set_xlim(0,max(vals)*1.27)
    ax.bar_label(bars,labels=[f"{v:,}" for v in vals],padding=4,fontsize=10)
    ax.set_xlabel("Demand count")
    ax.set_xticks([0,25000,50000,75000],["0","25k","50k","75k"])
    ax=fig.add_axes([.56,.222,.38,.485])
    sizes=[64,128,256,512,1024,4096,16384]
    vals=[int(row["timely49_"+str(i)]) for i in sizes]
    x=np.arange(len(vals))
    ax.set_title("Bounded parent history at 49 cycles")
    bars=ax.bar(x,vals,.58,color=JADE,zorder=3)
    ax.bar_label(bars,labels=[f"{v:,}" for v in vals],padding=4,color=JADE,weight="bold")
    ax.set_xticks(x,[f"{i:,}" for i in sizes])
    ax.set_yticks([0,1000,2000,3000,4000])
    ax.set_ylim(0,4100)
    ax.grid(axis="y",color=RULE)
    ax.set_xlabel("Parent entries  ·  up to four observed children per entry")
    fig.text(.045,.083,"Historical pointers become available after retirement. The bounded replay uses fully associative LRU on writes. The deployed A uses different replacement.",
             fontsize=9.5,color=MUTE)
    save(fig,"forks","Timing uses the observed child service and parent miss. These are replay opportunities with ideal branch selection. No new attention model is trained here.")


if __name__=="__main__":
    main()
