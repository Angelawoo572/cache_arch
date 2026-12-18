"""Secondary storage study. Keep the original transfer plans unchanged.

Use the two largest two-bank shapes from the first sweep. At each budget,
hold the original best scorer fixed, change the subcell precision, then
run the best early small design on all trees. No new weight fits.
"""
import argparse
from itertools import product
from statistics import mean, stdev, geometric_mean

from compact_live import (SEEDS, TREES, OUT, METHODS, PRIOR, QUERY, online,
                          read, setup, plan, execute, geometry)
from compact_results import paired, aggregate


def budgets():
    rows = [r for r in read(OUT/"screen.csv") if r["kind"] in METHODS and int(r["banks"])==2]
    sizes = sorted({int(r["bytes"]) for r in rows})
    for cap in sizes[-2:]:
        yield max((r for r in rows if int(r["bytes"])==cap),
                  key=lambda r:float(r["ipc_vs_off_pct"]))


def sensitivity(jobs):
    arms = {}
    for winner in budgets():
        b, k, _ = geometry(winner)
        kind = winner["kind"]
        for p in range(5):
            a = f"{kind}_{b}_{k}_{p}"
            arms[a] = (kind,b,k,p)
            for s in SEEDS:
                plan(s,a,kind,b,k,p)
    tasks = [("tree",s,a) for a,s in product(arms,SEEDS)]
    data = execute(tasks,jobs,True)
    control = {(r["arm"],int(r["seed"])):float(r["cycles"])
               for r in read(OUT/"screen_live.csv")}
    runs, summary = [], []
    for a,(kind,b,k,p) in arms.items():
        meta = dict(arm=a,kind=kind,bits=b,banks=k,precision=p,bytes=8*((1<<k)-1)*(1<<b))
        block = []
        for s in SEEDS:
            r = data["tree",s,a]
            cycles = r["cycles"]
            if (a,s) in control:
                assert cycles==control[a,s]
            hits = r.get("learned_cmp_load_hits",0)+r.get("learned_cmp_register_hits",0)
            block.append(dict(**meta,seed=s,cycles=cycles,run=r["run"],sha256=r["model_sha256"],
                              vs_legacy=control["legacy",s]/cycles,vs_off=control["off",s]/cycles,
                              hits=hits,depth=r["learned_cmp_depth"],scored=r["learned_cmp_scored"],
                              nodes=r.get("learned_cmp_nodes",0),macs=r.get("learned_cmp_macs",0),
                              pending=r["rob_pending"],dram=r["dram_bytes_per_ki"]))
        runs.extend(block)
        row = dict(meta)
        for base in ("legacy","off"):
            ratios = [r["vs_"+base] for r in block]
            row["ipc_vs_"+base+"_pct"] = 100*(geometric_mean(ratios)-1)
            row["sd_vs_"+base+"_pp"] = 100*stdev(ratios)
        for key in ("hits","depth","scored","nodes","macs","pending","dram"):
            row[key] = mean(r[key] for r in block)
        row["depth_on_hit"] = row["depth"]/row["hits"]
        summary.append(row)
    cap = min(r["bytes"] for r in summary)
    small = max((r for r in summary if r["bytes"]==cap),key=lambda r:r["ipc_vs_legacy_pct"])
    for r in summary:
        r["small"] = int(r["arm"]==small["arm"])
    online.write(OUT/"precision_live.csv",runs)
    online.write(OUT/"precision.csv",summary)
    print("Small budget",small,flush=True)


def smaller(jobs):
    row, = [r for r in read(OUT/"precision.csv") if int(r["small"])]
    tasks, plans = [], []
    for seed in SEEDS:
        path = plan(seed,"small",row["kind"],*geometry(row))
        plans.append(dict(seed=str(seed),arm="small",gate="unique",kind=row["kind"],
                          sha256=online.digest(path)))
        tasks.extend((n,seed,"small") for n in TREES)
    execute(tasks,jobs)
    base={(r["name"],int(r["seed"])):r for r in read(PRIOR/"transfer_live.csv")}
    archive={(r["name"],r["arm"],int(r["seed"])):r for r in read(QUERY/"joint_live.csv")}
    data=[r for n in TREES for r in paired(n,base,archive,plans)]
    ref={(r["name"],int(r["seed"])):r for r in read(OUT/"tree_live.csv") if r["arm"]=="winner"}
    for r in data:
        other=ref[r["name"],int(r["seed"])]
        r["main_cycles"]=other["cycles"]
        r["ipc_vs_main_pct"]=100*(float(other["cycles"])/r["cycles"]-1)
    summary=[]
    for lab,names in [*((n,[n]) for n in TREES),("held_out",TREES[1:]),("trees",TREES)]:
        batch=[r for r in data if r["name"] in names]
        summary.append(aggregate(lab,batch))
    online.write(OUT/"small_live.csv",data)
    online.write(OUT/"small.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=8)
    args=p.parse_args()
    setup()
    sensitivity(args.jobs)
    smaller(args.jobs)
