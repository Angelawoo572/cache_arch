"""Exact-input reuse. Select capacity on two early windows, then transfer."""
import sys
from statistics import geometric_mean
from query_runs import OUT, ROOT, TRAIN, SEEDS, one, setup, publish, read, online

SIZES=(16,32,64,128)


def make(arm,kind,size,seeds):
    for s in seeds:
        where=OUT/"plans"/str(s)
        cfg=(where/("q_"+kind+".txt")).read_text().strip()
        assert cfg.startswith("queryA ")
        publish(where/(arm+".txt"),cfg.replace("queryA ","queryReuse ",1)+f" {size}\n")


def choose():
    candidates=[]
    for size in SIZES:
        arm="cache_"+str(size)
        rows=[one((n,arm,SEEDS[0]),True) for n in TRAIN]
        old=[one((n,"old",SEEDS[0]),True) for n in TRAIN]
        ratios=[b["cycles"]/r["cycles"] for b,r in zip(old,rows)]
        hits=sum(r.get("learned_query_reused",0) for r in rows)
        misses=sum(r.get("learned_query_scored",0) for r in rows)
        candidates.append(dict(rows=size,bytes=37*size,arm=arm,**dict(zip(TRAIN,ratios)),
            ipc_ratio=geometric_mean(ratios),hits=hits,computed=misses,
            field_macs=sum(r.get("learned_query_field_macs",0) for r in rows)))
    best=max(candidates,key=lambda x:(x["ipc_ratio"],-x["bytes"]))
    for r in candidates:r["chosen"]=int(r is best)
    print("Selected capacity",best)
    online.write(OUT/"reuse_screen.csv",candidates)
    for k in ("cross","mlp"):make("reuse_"+k,k,best["rows"],SEEDS)


if __name__=="__main__":
    setup()
    if sys.argv[1]=="prepare":
        for k in SIZES:make("cache_"+str(k),"cross",k,SEEDS[:1])
    elif sys.argv[1]=="labels":
        print(*["cache_"+str(k) for k in SIZES])
    elif sys.argv[1]=="select":choose()
