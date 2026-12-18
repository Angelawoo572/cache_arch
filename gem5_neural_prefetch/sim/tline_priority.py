"""Follow-up. Give active future-key walks priority over the timeline scorer.

Sweep the occupancy at which A should defer on development key streams only.
Keep all network images fixed. Run one selected policy across all 35 inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, mean, stdev

from batch_slots import paced
from tline_live import ROOT, OUT, RAW, COMPACT, SEEDS, TEST, WINDOWS, length, selected
from tline_live import setup, online, read, write
from query_inputs import TRAIN


def config(seed,threshold):
    return RAW/f"priority/{threshold}/{seed}/{selected()}.txt"


def build():
    holds=[]
    for s in SEEDS:
        k=selected()
        prior=RAW/f"plans/{s}/{k}.txt"
        row,=[r for r in read(OUT/"plans.csv") if r["kind"]==k and int(r["seed"])==s]
        assert online.digest(prior)==row["sha256"]
        source=prior.read_text()
        stream,=[x for x in source.splitlines() if x.startswith("queryA ")]
        slots=int(stream.split()[5])
        for t in [0]+[2**i for i in range(slots.bit_length())]:
            f=config(s,t)
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text(source+f"walkPriority {t}\n")
            holds.append(dict(seed=s,threshold=t,source=row["sha256"],sha256=online.digest(f)))
    write(OUT/"priority_plans.csv",holds)


def choice():
    r,=[r for r in read(OUT/"priority_screen.csv") if int(r["chosen"])]
    return int(r["threshold"])


def simulate(name,seed,t,summary=False):
    cfg=config(seed,t)
    kind=selected()
    f,=[r for r in read(OUT/"priority_plans.csv")
        if int(r["seed"])==seed and int(r["threshold"])==t]
    w=WINDOWS[name]
    job=online.request(w,kind,*length(w),cfg.parent)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    assert f["sha256"]==job["sha256"][str(cfg)]
    assert f["source"]==online.digest(RAW/f"plans/{seed}/{kind}.txt")
    r=online.run(job,"timeline_priority",summary)
    r.update(name=name,seed=seed,model_sha256=f["sha256"])
    def counter(k):
        return r.get("learned_tl_"+k,0)
    assert counter("lookups")>0 and counter("lookups")==counter("miss")+counter("hits")
    assert counter("hits")==sum(counter(k) for k in ("deferred","busy","drops","updates"))
    return r


def read_priority(name,seed,kind,summary=True):
    assert kind==selected()
    return simulate(name,seed,choice(),summary)


def execute(tasks,limit):
    table={}
    with ThreadPoolExecutor(limit) as pool:
        for i,(key,r) in enumerate(paced(pool,simulate,tasks,limit),1):
            table[key]=r
            print(i,"/",len(tasks),*key,int(r["cycles"]),"cycles",
                  r.get("learned_tl_deferred",0),"deferred",flush=True)
    return table


def screen(jobs):
    build()
    levels=sorted({int(r["threshold"]) for r in read(OUT/"priority_plans.csv")})
    tasks=list(product(TRAIN,SEEDS,levels))
    data=execute(tasks,jobs)
    base={(r["name"],int(r["seed"])):float(r["cycles"]) for r in read(COMPACT/"training_live.csv")}
    raw={(r["name"],int(r["seed"])):float(r["cycles"]) for r in read(OUT/"screen_runs.csv")
         if r["kind"]==selected()}
    details=[]
    for n,s,t in tasks:
        r=data[n,s,t]
        if t==0:
            assert r["cycles"]==raw[n,s]
        d=dict(name=n,seed=s,threshold=t,cycles=r["cycles"],prior_cycles=base[n,s],
               change_pct=100*(base[n,s]/r["cycles"]-1),run=r["run"])
        for m in ("tl_updates","tl_grants","tl_deferred","mac_wait","query_busy","mac_drops"):
            d[m]=r.get("learned_"+m,0)
        details.append(d)
    write(OUT/"priority_trials.csv",details)
    results=[]
    for t in levels:
        by_input={n:100*(geometric_mean(base[n,s]/data[n,s,t]["cycles"] for s in SEEDS)-1)
                  for n in TRAIN}
        ratios=[geometric_mean(base[n,s]/data[n,s,t]["cycles"] for n in TRAIN) for s in SEEDS]
        results.append(dict(threshold=t,**by_input,minimum_pct=min(by_input.values()),
                            geomean_pct=100*(geometric_mean(ratios)-1),sd_pp=100*stdev(ratios),
                            updates=mean(r["tl_updates"] for r in details if r["threshold"]==t)))
    # Preserve the weaker of the two existing branching inputs. Mean IPC
    # and lower compute break ties. No transfer result enters this choice.
    best=max(results,key=lambda r:(r["minimum_pct"],r["geomean_pct"],-r["updates"]))
    for row in results:
        row["chosen"]=int(row is best)
    write(OUT/"priority_screen.csv",results)
    print("Selected",best,flush=True)


def transfer(jobs):
    times={}
    for r in read(OUT/"transfer_live.csv"):
        folder=ROOT/r["run"]
        elapsed=(folder/"complete.json").stat().st_mtime-(folder/"request.json").stat().st_mtime
        times[r["name"],int(r["seed"])]=elapsed
    tasks=sorted(product(TEST,SEEDS,[choice()]),key=lambda t:-times[t[:2]])
    execute(tasks,jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("screen","transfer","all"))
    p.add_argument("--jobs",type=int,default=36)
    args=p.parse_args()
    setup()
    if args.mode!="transfer":
        screen(args.jobs)
    if args.mode!="screen":
        transfer(args.jobs)
