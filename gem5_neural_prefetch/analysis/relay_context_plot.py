"""Plot the address and timing diagnostics, separately from IPC."""
import numpy as np
from group_trials import read
from relay_inputs import OUT
from path_results import plt, INK, MUTE, RULE, JADE, RED, BLUE, header
from relay_plots import save

def main():
    fig,(a,b)=plt.subplots(1,2,figsize=(13.5,6.65))
    fig.subplots_adjust(left=.094,right=.951,top=.732,bottom=.212,wspace=.295)
    header(fig,"Why changing the field score has limited reach",
           "Fast trace replay   /   Original search tree. These counts describe observations and timing opportunities, not measured speedups.")
    d=[v for v in read(OUT/"key_compare.csv") if v["name"]=="tree"]
    z=np.arange(len(d))
    count=np.array([int(r["correct"]) for r in d])
    share=100*count/int(d[0]["key_visible"])
    a.set_title("A    Can we choose a child once the node returns?")
    a.bar(z,share,color=[BLUE if x<99 else JADE for x in share],width=.66)
    a.set(xticks=z,xticklabels=[r["bits"] for r in d],ylim=(0,118),
          ylabel="Resolved directions (%)",xlabel="High bits retained per comparison operand")
    for i,h in enumerate(share):
        a.text(i,h+3,f"{h:.1f}",ha="center",color=INK,size=9)
    a.set_yticks([0,25,50,75,100])
    d=[v for v in read(OUT/"horizons.csv") if v["name"]=="tree" and int(v["bounded_offers"])]
    b.set_title("B    Does a saved target arrive in time?")
    x=np.arange(len(d))
    for i,k,color in ((0,"21",JADE),(1,"51",RED)):
        pos=x+(i-.5)*.38
        y=[int(v["bounded_fits_"+k]) for v in d]
        b.bar(pos,y,width=.35,color=color,label=k+" cycles to issue")
        for j,h in zip(pos,y):
            b.text(j,h+1,f"{h}",ha="center",color=INK,size=10)
    b.set(xticks=x,xticklabels=[v["hops"] for v in d],ylim=(0,max(int(v["bounded_fits_21"]) for v in d)*1.22),
          ylabel="Correct and timely residual targets",xlabel="Hop from the miss that starts the prediction")
    b.legend(frameon=False,loc="upper right")
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=RULE)
    fig.text(.045,.098,"A   Only 32,087 transitions with a previously retired query key and a source miss. Roles were identified offline. Equal prefixes abstain.",
             size=9.5,color=MUTE)
    save(fig,"context","B   256 path entries before gating. Each bar uses its own set of targets. The two fixed delays test sensitivity to translation time.")
if __name__=="__main__":
    main()
