"""Publication figures for the learned selector, live controls and memory budget."""
import argparse
from statistics import mean,stdev
import numpy as np
from matplotlib.patches import FancyBboxPatch
from retain_plots import plt, INK, MUTE, JADE, BLUE, RED, GOLD, SLATE, RULE, LIGHT, PALE, GRAY, header, read
from query_runs import OUT, SEEDS

NAMES={"cross":"Cross ×1","cross2":"Cross ×2","attention1":"Self ×1","attention2":"Self ×2",
       "encdec":"Encoder–decoder","mlp":"MLP"}
LABELS={"key_new4":"4-way, new keys","key_new2":"2-way, new keys",
        "radix4":"4-way, route +32","radix_base":"4-way, route +0"}
PURPLE="#774BA1"
COLORS=[JADE,"#5DACA5",BLUE,"#83A9D5",PURPLE,GOLD]


def save(fig,name,note):
    fig.text(.045,.03,note,fontsize=9.5,color=MUTE)
    fig.savefig(OUT/(name+".png"),facecolor="white",dpi=155)
    plt.close(fig)


def design():
    fig=plt.figure(figsize=(14.1,8.6))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,14.1),ylim=(0,8.6))
    ax.axis("off")
    def box(x,y,w,h,title,body,fill=GRAY,color=INK):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.09",facecolor=fill,edgecolor="none"))
        ax.text(x+.15,y+h-.32,title,color=color,weight="bold",fontsize=11.8)
        ax.text(x+.15,y+h-.52,body,color=INK,va="top",linespacing=1.4,fontsize=10.55)
    def edge(x,y,u,v,c=MUTE):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.5,color=c,mutation_scale=13))
    ax.text(.48,8.02,"How A learns which pointer to follow",size=21,weight="bold")
    ax.text(.5,7.61,"Only retired evidence updates the tables. Each future operand has to arrive through the cache hierarchy.",size=12,color=MUTE)
    ax.text(.5,7.1,"1     DISCOVER AT RETIREMENT",size=10.5,weight="bold",color=BLUE)
    box(.5,5.41,3.72,1.42,"Find a possible key stream","Track address steps by PC.\nA repeated nonzero stride suggests\na possible stream of query values.",PALE,BLUE)
    box(4.7,5.41,4.04,1.42,"Verify the link","A pointer in one line names the next\nvisited line. Record its word position\nand the candidate key bits.",PALE,BLUE)
    box(9.23,5.41,4.35,1.42,"Keep discriminating bits","At each depth, keep bits stable within\na field and different across fields.\nRemember the root and prefix targets.",PALE,BLUE)
    edge(4.23,6.11,4.68,6.11,BLUE)
    edge(8.75,6.11,9.21,6.11,BLUE)
    ax.text(.5,4.99,"2     LAUNCH AND FOLLOW",size=10.5,weight="bold",color=JADE)
    box(.5,2.83,2.94,1.87,"Gate A   ·   MLP","Interval, service, fanout,\nsupport and path length.\nPick a lead or skip.\n46 MACs per eligible key.",LIGHT,JADE)
    box(3.86,2.83,2.98,1.87,"Get the real key","Extrapolate the load\naddress. Read the word.\nStart at a prefix hit or\nthe previously seen root.",LIGHT,JADE)
    box(7.26,2.83,3.13,1.87,"Cross-attention","Query from key evidence\nand depth. Compare up to\nfour field tokens. Select\none observed offset.",LIGHT,JADE)
    box(10.8,2.83,2.78,1.87,"Read the field","Translate, probe and\nread one word. Its\nvalue provides the\nnext node address.",LIGHT,JADE)
    for x in [3.45,6.85,10.4]:edge(x,3.73,x+.39,3.73,JADE)
    ax.plot([12.2,12.2,8.79],[2.81,2.52,2.52],lw=1.4,color=JADE)
    edge(8.79,2.52,8.79,2.81,JADE)
    ax.text(9.05,2.27,"Repeat while a next field is known",color=JADE,size=9.8)
    ax.text(.5,2.23,"3     ISSUE THROUGH THE EXISTING PORTS",size=10.5,weight="bold")
    box(.5,.67,2.66,1.27,"Fast","Stride + SPP\nRuns independently.")
    box(3.49,.67,3.35,1.27,"Temporal A","Retain the list jumps and\nadd the query walk.")
    box(7.17,.67,3.07,1.27,"Gate B and B","Unchanged producer and\nconsumer prediction.")
    box(10.57,.67,3.01,1.27,"Shared ML issue","A and B share MACs,\ntranslation and L2 issue.","#FFF0D9",GOLD)
    edge(5.1,2.81,5.1,1.97)
    edge(10.25,1.31,10.56,1.31)
    ax.plot([6.3,6.3,12.1],[.65,.52,.52],lw=1.3,color=MUTE)
    edge(12.1,.52,12.1,.67)
    save(fig,"architecture","A step can end at a missing relation, a null or invalid pointer, a dropped request or the depth limit. The two neural networks in this drawing have frozen weights.")


def selector():
    rows=read(OUT/"field_no_key.csv")
    verified=read(OUT/"association.csv")
    fig=plt.figure(figsize=(13.5,6.9))
    header(fig,"Does the current key tell us which branch to take?",
           "At each depth the hardware learns which key bits distinguish the pointer fields. The two tests below remove this information in different ways.")
    ax=fig.add_axes([.16,.25,.307,.455])
    ax.set_title("Early validation   /   field accuracy")
    for j,(metric,c) in enumerate([("mean_top1",SLATE),("with_key",JADE)]):
        v=[100*mean(float(r[metric]) for r in rows if r["kind"]==k) for k in NAMES]
        bars=ax.barh(np.arange(len(v))+(j-.5)*.38,v,height=.345,color=c,zorder=3)
        ax.bar_label(bars,labels=[f"{a:.1f}%" for a in v],padding=3,color=c,fontsize=9)
    ax.set_xlim(0,122)
    ax.set_xticks([0,25,50,75,100])
    ax.set_yticks(range(6),NAMES.values())
    ax.invert_yaxis()
    ax.grid(axis="x",color=RULE)
    fig.text(.16,.79,"■ With key",weight="bold",color=JADE)
    fig.text(.27,.79,"■ Retrained without key",weight="bold",color=SLATE)
    ax=fig.add_axes([.66,.25,.29,.455])
    ax.set_title("Other layouts   /   eligible starts")
    for j,(metric,c) in enumerate([("1",RED),("0",BLUE)]):
        v=[100*mean(int(r["ready"])/int(r["starts"]) for r in verified if r["kind"]=="cross" and r["random_key"]==metric and r["name"]==n) for n in LABELS]
        bars=ax.barh(np.arange(len(v))+(j-.5)*.36,v,height=.33,color=c,zorder=3)
        ax.bar_label(bars,labels=[f"{a:.2f}%" for a in v],color=c,fontsize=9,padding=3)
    ax.set_xlim(0,127)
    ax.set_xticks([0,25,50,75,100])
    ax.set_yticks(range(4),LABELS.values())
    ax.invert_yaxis()
    ax.grid(axis="x",color=RULE)
    fig.text(.659,.79,"■ Original key",color=BLUE,weight="bold")
    fig.text(.79,.79,"■ Random key",color=RED,weight="bold")
    fig.text(.045,.118,"Left   ·   Mean of the two training programs over five fits. The correct field was present. The 61,099 validation events contain only 68 distinct feature snapshots.",fontsize=9.5,color=MUTE)
    fig.text(.045,.078,"Right   ·   Keep addresses and pointer observations unchanged. Replace candidate keys with independent random bits and rebuild the associations from scratch.",fontsize=9.5,color=MUTE)
    save(fig,"key","These replay tests measure information and discovery. Live gem5 tests measure the effect of execution cost, contention and the changing demand schedule.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("figures",nargs="+",choices=["design","selector","screen","runtime","traffic"])
    for f in p.parse_args().figures:globals()[f]()
