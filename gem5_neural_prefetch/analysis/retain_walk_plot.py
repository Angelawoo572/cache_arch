"""Separate early start, remembering a prefix and walking the next pointers."""
from retain_plots import plt, read, OUT, header, save, INK, JADE, BLUE, RED, MUTE, RULE, GOLD
import numpy as np


def plot():
    subset=[r for r in read(OUT/"walk_root.csv") if r["name"]=="radix4"]
    p={(int(r["depth"]),int(r["lead"]),int(r["extra_delay"])):r for r in subset}
    ceiling,={int(r["possible"]) for r in subset}
    queries,={int(r["queries"]) for r in subset}
    lead=sorted({k[1] for k in p})
    lat=sorted({k[2] for k in p})
    fig=plt.figure(figsize=(13.8,7.2))
    header(fig,"How early can a remembered path start a trie search?",
           f"Timing replay with ideal branch selection. Same {queries:,} keys and {ceiling:,} residual visits in every trial. Both starts pay 49 cycles.")
    for i,(metric,title) in enumerate([("timely","Timely residual visits  ·  thousands"),
                                       ("reads","Node reads  ·  thousands")]):
        ax=fig.add_axes([.081+i*.31,.254,.254,.425])
        ax.set_title(title,fontsize=11.5)
        x=np.arange(len(lead))
        for d,c in [(0,BLUE),(4,JADE)]:
            vals=[int(p[d,k,0][metric])/1000 for k in lead]
            ax.plot(x,vals,lw=2.4,marker="o" if d else "s",ms=5.5,color=c,zorder=3)
            if i==1:
                ax.text(2.5,vals[3]+9,f"{vals[3]:.1f}k",ha="center",color=c,weight="bold")
        ax.set_xticks(x,lead)
        ax.set_xlabel("Lookahead in queries")
        ax.set_ylim(0,80 if i==0 else 290)
        ax.grid(axis="y",color=RULE)
    ax=fig.add_axes([.703,.254,.251,.425])
    ax.set_title("Extra work at each branch",fontsize=11.5)
    x=np.arange(len(lat))
    for j,(k,c) in enumerate([(0,GOLD),(4,JADE)]):
        vals=[int(p[4,k,t]["timely"])/1000 for t in lat]
        bars=ax.bar(x+(j-.5)*.37,vals,width=.355,color=c,zorder=3)
        ax.bar_label(bars,labels=[f"{v:.1f}" for v in vals],color=c,fontsize=8.6,padding=3)
    ax.set_xticks(x,lat)
    ax.set_ylim(0,80)
    ax.set_xlabel("Extra cycles per step")
    ax.grid(axis="y",color=RULE)
    fig.text(.08,.779,"■  From root",color=BLUE,weight="bold")
    fig.text(.218,.779,"●  From saved depth 4",color=JADE,weight="bold")
    fig.text(.70,.779,"■  Current key",color=GOLD,weight="bold")
    fig.text(.824,.779,"■  Four ahead",color=JADE,weight="bold")
    fig.text(.703,.74,"Depth 4   /   timely visits in thousands",color=MUTE,fontsize=9.5)
    fig.text(.045,.092,"Positive lookahead also reads one key per query. Node reads include hits. The model uses eight active walks, four cycles between reads and measured service.",
             color=MUTE,fontsize=9.5)
    save(fig,"walk","The selector knows the key stream, node layout and termination. Cache interference, eviction, translation misses and prediction errors could change the result.")


def concept():
    from matplotlib.patches import FancyBboxPatch
    from retain_plots import LIGHT, PALE, GRAY
    fig=plt.figure(figsize=(14.7,8.5))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,14.7),ylim=(0,8.5))
    ax.axis("off")
    ax.text(.51,7.96,"Temporal A can use a previous path before a pointer returns",fontsize=20,weight="bold")
    ax.text(.53,7.51,"An existing jump for repeat visits, plus a proposed way to start a different query early.",fontsize=12,color=MUTE)

    def box(x,y,w,h,title,body,color=INK,fill=GRAY):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03,rounding_size=0.08",
                                  facecolor=fill,edgecolor="none"))
        ax.text(x+.16,y+h-.32,title,color=color,weight="bold",size=11.9)
        ax.text(x+.16,y+h-.51,body,color=INK,va="top",linespacing=1.41,size=10.5)

    def arr(x,y,end,v,color=MUTE):
        ax.annotate("",xy=(end,v),xytext=(x,y),
                    arrowprops=dict(arrowstyle="-|>",color=color,lw=1.45,mutation_scale=13))

    ax.text(.52,6.99,"REPEATED CHAIN     /     measured in gem5",weight="bold",size=10.7,color=BLUE)
    box(.52,5.18,2.97,1.5,"P misses in L1","P is still outstanding.\nThe address and PC tag\nselect a saved path.",BLUE,PALE)
    box(3.94,5.18,3.16,1.5,"Temporal memory","Observed P → Q → R → S\nSave the offsets to later\nnodes when loads retire.",BLUE,PALE)
    box(7.55,5.18,3.05,1.5,"Gate A + hop scores","Estimate whether each\njump can help. Rank the\nvalid destinations.",BLUE,PALE)
    box(11.05,5.18,3.07,1.5,"Send R, S or neither","A jump can overlap the\nwait for P. Returned data\ncan extend the chain.",BLUE,PALE)
    for x in (3.49,7.10,10.60):
        arr(x+.02,5.91,x+.43,5.91,BLUE)
    ax.text(.52,4.63,"BRANCHING SEARCH     /     proposal motivated by timing replay",weight="bold",size=10.7,color=JADE)
    box(.52,2.46,2.97,1.85,"Plan the start","Use past key spacing,\nservice and queue load.\nGate A selects a lead or\nskips the query.",JADE,LIGHT)
    box(3.94,2.46,3.16,1.85,"Read the actual key","Predict its address from\na verified stream. Wait\nfor data. Find a saved\nprefix or a known root.",JADE,LIGHT)
    box(7.55,2.46,3.05,1.85,"Choose the field","Query with key and depth.\nScore observed fields by\ncross-attention. Stop if\nconfidence is low.",JADE,LIGHT)
    box(11.05,2.46,3.07,1.85,"Read the child","Select one real pointer\nfrom a returned line.\nIssue only while the\nremaining lead permits.",JADE,LIGHT)
    for x in (3.49,7.10,10.60):
        arr(x+.02,3.35,x+.43,3.35,JADE)
    ax.plot([12.61,12.61,9.07],[2.43,2.15,2.15],color=JADE,lw=1.45)
    arr(9.07,2.15,9.07,2.44,JADE)
    ax.text(9.59,1.87,"Next line returns",size=9.9,color=JADE)
    box(.52,.61,6.58,1.01,"Online feedback","Publish verified links after retirement. Keep weights fixed.")
    box(7.55,.61,6.57,1.01,"Shared issue to L2","A and B share slots. Fast, Gate B and B stay active.")
    save(fig,"proposal","The trie replay supplies the field and layout. Discovering the stream and choosing fields online still require a live experiment.")


if __name__=="__main__":
    plot()
    concept()
