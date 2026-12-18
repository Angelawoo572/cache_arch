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
    fig.text(.045,.118,"Left   ·   Mean of the two training programs over five fits. The correct field was present. The 61,099 validation events contain only 208 distinct feature snapshots.",fontsize=9.5,color=MUTE)
    fig.text(.045,.078,"Right   ·   Keep addresses and pointer observations unchanged. Replace candidate keys with independent random bits and rebuild the associations from scratch.",fontsize=9.5,color=MUTE)
    save(fig,"key","These replay tests measure information and discovery. Live gem5 tests measure the effect of execution cost, contention and the changing demand schedule.")

def screen():
    rows={r["arm"]:r for r in read(OUT/"screen.csv")}
    fig=plt.figure(figsize=(13.7,6.9))
    header(fig,"How much lead and how much memory does a search need?",
           "Early gem5 selection windows. IPC is relative to Fast+B with the previous temporal A. All three comparisons use the same network fit.")
    ax=fig.add_axes([.085,.259,.37,.439])
    leads=[0,1,2,4,8,16]
    x=np.arange(len(leads))
    for name,c,label in [("key_train4",JADE,"4-way"),("key_train2",BLUE,"2-way")]:
        a=[1+float(rows["lead"+str(k)][name])/100 for k in leads]
        ax.plot(x,a,marker="o",lw=2.4,color=c,label=label)
        ax.axhline(1+float(rows["geom_base"][name])/100,ls="--",lw=1.5,color=c)
    ax.set_title("Override the gate's lead   /   8 walks")
    ax.set_xticks(x,leads)
    ax.set_yticks([1,1.5,2,2.5,3,3.5])
    ax.set_ylim(.88,3.55)
    ax.set_xlabel("Queries ahead")
    ax.set_ylabel("IPC ratio")
    ax.grid(axis="y",color=RULE)
    ax=fig.add_axes([.661,.222,.277,.51])
    choose=["root","small","middle","fold","base","deeper","narrow","wide","short","medium"]
    names=["Root only","Depth 2  ·  16 rows","Depth 3  ·  64","Depth 4  ·  64","Depth 4  ·  256","Depth 6  ·  256","4 active walks","16 active walks","Depth cap 8","Depth cap 16"]
    vals=[1+float(rows["geom_"+z]["ipc_vs_old_pct"])/100 for z in choose]
    colors=[JADE if rows["geom_"+z]["chosen"]=="1" else (BLUE if z=="base" else SLATE) for z in choose]
    ax.set_title("Learned lead   /   mean IPC ratio")
    bars=ax.barh(range(len(names)),vals,height=.63,color=colors,zorder=3)
    ax.bar_label(bars,labels=[f"{v:.2f}×" for v in vals],padding=3,fontsize=9)
    ax.set_xlim(0,3.32)
    ax.set_yticks(range(len(names)),names,fontsize=10)
    ax.invert_yaxis()
    ax.grid(axis="x",color=RULE)
    fig.text(.084,.784,"●  4-way",color=JADE,weight="bold")
    fig.text(.19,.784,"●  2-way",color=BLUE,weight="bold")
    fig.text(.287,.784,"- -   Learned lead",color=MUTE,weight="bold")
    fig.text(.66,.804,"■  Reference",color=BLUE,weight="bold")
    fig.text(.807,.804,"■  Selected",color=JADE,weight="bold")
    fig.text(.045,.098,"Each bar varies one setting from the reference with 256 prefix rows at depth 4, eight concurrent searches and a 24-level cap. Green marks the selected geometry.",
             color=MUTE,fontsize=9.5)
    save(fig,"screen","The reference geometry uses single-head cross-attention. Forced choices keep the cost of scoring all leads. The right panel uses a geometric mean over the two windows.")

def runs(prefix):
    return {(r["name"],r["arm"],int(r["seed"])):r for r in read(OUT/(prefix+"live.csv"))}


def runtime():
    rows=runs("transfer_")
    cost={r["kind"]:r for r in read(OUT/"hardware.csv")}
    fig=plt.figure(figsize=(14.5,8.25))
    header(fig,"Which network gets the pointer to the CPU in time?",
           "Measured IPC over Fast+B with the previous temporal A. Each field selector uses the same Gate A, discovered candidates and issue resources.")
    keys=list(NAMES)
    for j,k in enumerate(keys):
        fig.text([.072,.202,.334,.451,.574,.788][j],.797,"● "+NAMES[k],color=COLORS[j],weight="bold")
    scale=0
    for n in LABELS:
        for k in keys:
            scale=max(scale,max(1+float(rows[n,"q_"+k,s]["ipc_vs_old_pct"])/100 for s in SEEDS))
    for i,(n,name) in enumerate(LABELS.items()):
        ax=fig.add_axes([.069+i*.235,.402,.197,.30])
        ax.set_title(name,size=11.5)
        ax.set_xlim(-.6,len(keys)-.4)
        ax.set_ylim(0,scale*1.19)
        ax.axhline(1,lw=1,ls="--",color=MUTE)
        ax.grid(axis="y",color=RULE)
        ax.set_xticks([])
        if i:ax.set_yticklabels([])
        else:ax.set_ylabel("IPC ratio")
        for j,k in enumerate(keys):
            vals=[1+float(rows[n,"q_"+k,s]["ipc_vs_old_pct"])/100 for s in SEEDS]
            ax.bar(j,mean(vals),color=COLORS[j],width=.78,zorder=2)
            ax.scatter(j+np.linspace(-.18,.18,5),vals,s=10,color=INK,zorder=4,edgecolors="white",linewidths=.35)
            ax.text(j,max(vals)+.035*scale,f"{mean(vals):.2f}",fontsize=8.4,color=INK,ha="center")
    left=.057
    pos=[.34,.441,.54,.637,.75,.899]
    for j,k in enumerate(keys):
        fig.text(pos[j],.29,NAMES[k],color=COLORS[j],weight="bold",ha="center",size=10.1)
    for i,(metric,caption) in enumerate([("two_cycles","Two fields   /   cycles"),("four_cycles","Four fields   /   cycles"),("four_macs","Four fields   /   MACs"),("added_bytes","Extra state and weights   /   B")]):
        y=.247-i*.043
        fig.text(left,y,caption,color=MUTE,size=10)
        for j,k in enumerate(keys):
            fig.text(pos[j],y,f"{int(cost[k][metric]):,}",ha="center",size=10)
    save(fig,"runtime","Bars show mean IPC ratios. Dots show individual fits. Latencies charge the shared inference unit per field decision. Total time also includes translation, queueing and memory.")


def traffic():
    data={(r["name"],r["arm"]):r for r in read(OUT/"transfer_effects.csv")}
    fig=plt.figure(figsize=(14.5,7.5))
    header(fig,"Timely coverage and the cost of the added traffic",
           "Five-fit means on the four branching inputs. Packet first uses and demand coverage count different events.")
    models=[("old","Previous A",SLATE),("q_cross","Query cross-attention",JADE),("q_mlp","Query MLP",GOLD)]
    for x,(_,label,color) in zip([.065,.25,.515],models):
        fig.text(x,.794,"■  "+label,color=color,weight="bold")
    for i,(metric,title) in enumerate([("accuracy","Packet accuracy  (%)"),("timeliness","First-use timeliness  (%)"),
                                        ("coverage","Timely NoPF miss coverage  (%)"),("dram_vs_old_pct","DRAM bytes per instruction change  (%)"),
                                        ("controller_avg_read_queue","Mean DRAM read queue"),("macs_per_load","System MACs per load")]):
        ax=fig.add_axes([.069+(i%3)*.316,.471-(i//3)*.315,.259,.215])
        ax.set_title(title,fontsize=11)
        ax.grid(axis="y",color=RULE)
        ax.axhline(0,color=MUTE,lw=.7)
        ax.set_xticks(range(4),["New 4","New 2","Trie +32","Trie +0"],fontsize=9)
        for j,(arm,_,color) in enumerate(models):
            vals=[data[n,arm][metric] for n in LABELS]
            ax.bar(np.arange(4)+(j-1)*.245,[float(v) if v else np.nan for v in vals],width=.224,color=color,zorder=3)
    save(fig,"traffic","New 4 and New 2 change the order of key bits, node allocation and pointer offsets. The two earlier tries read their first word at different byte offsets. Blank ratios are undefined.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("figures",nargs="+",choices=["design","selector","screen","runtime","traffic"])
    for f in p.parse_args().figures:globals()[f]()
