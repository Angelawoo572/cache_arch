"""One early gem5 geometry screen. Lock all later cases to the same choices."""
import sys
from statistics import geometric_mean
from query_runs import TRAIN, SEEDS, OUT, ROOT, one, publish, online, read, setup
from qfield import FAMILIES

# depth, prefix rows, concurrent walks, maximum levels, diagnostic lead.
# Include root only, the previous timing replay point, smaller allocations,
# and bounded concurrency and depth alternatives. Use one axis per comparison.
REF=(4,256,8,24,-1)
GRID=dict(base=REF,root=(0,0,8,24,-1),small=(2,16,8,24,-1),
          middle=(3,64,8,24,-1),fold=(4,64,8,24,-1),
          deeper=(6,256,8,24,-1),narrow=(4,256,4,24,-1),
          wide=(4,256,16,24,-1),short=(4,256,8,8,-1),medium=(4,256,8,16,-1))
FORCE={"lead"+str(d):(*REF[:-1],d) for d in (0,1,2,4,8,16)}
SCREEN={**{"geom_"+k:("cross",v) for k,v in GRID.items()},
        **{k:("cross",v) for k,v in FORCE.items()},
        **{"screen_"+k:(k,REF) for k in FAMILIES if k!="cross"}}


def plans(arms,seeds):
    for s in seeds:
        path=OUT/"plans"/str(s)
        path.mkdir(exist_ok=True,parents=True)
        model=(OUT/"models"/str(s)).relative_to(ROOT)
        for label,(kind,args) in arms.items():
            files=f"{model}/{kind}.txt {model}/gate.txt"
            publish(path/(label+".txt"),f"queryA {files} "+" ".join(map(str,args))+"\n")


def select():
    s=SEEDS[0]
    old={n:one((n,"old",s),True) for n in TRAIN}
    data=[]
    for label,(kind,(d,size,w,lim,force)) in SCREEN.items():
        rows=[one((n,label,s),True) for n in TRAIN]
        ipc=[old[n]["cycles"]/r["cycles"] for n,r in zip(TRAIN,rows)]
        data.append(dict(arm=label,kind=kind,depth=d,rows=size,walks=w,cap=lim,force=force,
            **{n:100*(ratio-1) for n,ratio in zip(TRAIN,ipc)},ipc_vs_old_pct=100*(geometric_mean(ipc)-1),
            nodes=sum(r.get("learned_query_nodes",0) for r in rows),
            stable_hits=sum(r.get("learned_query_shortcut",0) for r in rows),
            full=sum(r.get("learned_query_full",0) for r in rows),
            macs=sum(r.get("learned_macs",0) for r in rows)))
    best=max((r for r in data if r["arm"].startswith("geom_")),
             key=lambda r:(r["ipc_vs_old_pct"],-r["rows"],-r["walks"]))
    for r in data:r["chosen"]=int(r is best)
    online.write(OUT/"screen.csv",data)
    print("Selected",best,flush=True)
    config=SCREEN[best["arm"]][1]
    plans({"q_"+k:(k,config) for k in FAMILIES},SEEDS)


if __name__=="__main__":
    setup()
    if sys.argv[1]=="prepare":
        plans(SCREEN,SEEDS[:1])
    elif sys.argv[1]=="labels":print(*SCREEN)
    elif sys.argv[1]=="select":select()
