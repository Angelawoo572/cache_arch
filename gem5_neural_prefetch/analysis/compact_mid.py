"""Check whether a greater supply of alternatives changes the ranker comparison.

This secondary arm changes precision at the original directory budget.
It does not replace the plan used on the full workload set.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, stdev
from batch_slots import paced
from compact_live import (SEEDS, TREES, OUT, METHODS, PRIOR, QUERY, online,
                          read, setup, plan, run, geometry)
from compact_results import paired, aggregate


def run_all(jobs):
    sweep=read(OUT/"precision.csv")
    n=max(int(r["bytes"]) for r in sweep)
    best=max((r for r in sweep if int(r["bytes"])==n),key=lambda r:float(r["ipc_vs_legacy_pct"]))
    plans=[]
    for k,seed in product(METHODS,SEEDS):
        arm="mid_"+k
        path=plan(seed,arm,k,*geometry(best))
        plans.append(dict(seed=str(seed),arm=arm,gate="unique",kind=k,sha256=online.digest(path)))
    todo=list(product(TREES,SEEDS,["mid_"+k for k in METHODS]))
    with ThreadPoolExecutor(jobs) as pool:
        for i,(job,row) in enumerate(paced(pool,run,todo,jobs),1):
            print(i,"/",len(todo),*job,row["cycles"],flush=True)
    base={(r["name"],int(r["seed"])):r for r in read(PRIOR/"transfer_live.csv")}
    archive={(r["name"],r["arm"],int(r["seed"])):r for r in read(QUERY/"joint_live.csv")}
    with ThreadPoolExecutor(3) as pool:
        data=[r for batch in pool.map(lambda name:paired(name,base,archive,plans),TREES) for r in batch]
    ref={(r["name"],int(r["seed"]),r["kind"]):r for r in read(OUT/"tree_live.csv")}
    mlp={(r["name"],r["seed"]):r for r in data if r["kind"]=="mlp"}
    for r in data:
        name,seed,k=r["name"],int(r["seed"]),r["kind"]
        r.update(bits=best["bits"],banks=best["banks"],precision=best["precision"],
                 main_cycles=ref[name,seed,best["kind"]]["cycles"],
                 before_cycles=ref[name,seed,k]["cycles"],
                 mlp_cycles=mlp[name,seed]["cycles"])
    summary=[]
    for lab,names in [*((n,[n]) for n in TREES),("held_out",TREES[1:]),("trees",TREES)]:
        for k in METHODS:
            batch=[r for r in data if r["name"] in names and r["kind"]==k]
            a=aggregate(lab,batch)
            for other in ("before","mlp"):
                ratios=[float(r[other+"_cycles"])/float(r["cycles"]) for r in batch]
                fits=[geometric_mean(x for x,r in zip(ratios,batch) if int(r["seed"])==s) for s in SEEDS]
                a["ipc_vs_"+other+"_pct"]=100*(geometric_mean(fits)-1)
                a["sd_vs_"+other+"_pp"]=100*stdev(fits)
                a["wins_"+other]=sum(v>1 for v in ratios)
            summary.append(dict(kind=k,precision=best["precision"],**a))
    online.write(OUT/"mid_live.csv",data)
    online.write(OUT/"mid.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=16)
    args=p.parse_args()
    setup()
    run_all(args.jobs)
