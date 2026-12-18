"""Five fits per encoder. Freeze the family on development IPC before transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, stdev

from batch_slots import paced
from compact_extra_inputs import ROOT, online, read, setup, length, SEEDS
from compact_extra_live import plan
from tline_data import OUT, RAW, TRAIN, COMPACT, chosen, write

FOCUS=("walk_test","unseen_walk","unseen_tree","bucket_test","radix4")
MODELS=("self","self2","cross","gru","lstm","tcn","tgnn","mlp")
WINDOWS={r["input"]:r["window"] for r in read(COMPACT/"ipc.csv")}
TEST=tuple(n for n in WINDOWS if n not in TRAIN)
assert len(TEST)==35 and len(TRAIN)==5 and set(FOCUS)<=set(TEST)


def build():
    layout=chosen()
    geom=" ".join(layout[k] for k in ("slots","first","spacing","replacement"))
    rows=read(OUT/"selected.csv")
    assert len(rows)==len(MODELS)*len(SEEDS)
    plans=[]
    for row in rows:
        k,s=row["kind"],int(row["seed"])
        base=plan(s)
        model=OUT/f"models/{s}/{k}.txt"
        cfg=RAW/f"plans/{s}/{k}.txt"
        cfg.parent.mkdir(parents=True,exist_ok=True)
        extension=f"timelineA {model.relative_to(ROOT)} {geom} {row['cut']} {row['degree']}"
        cfg.write_text(base.read_text().rstrip()+"\n"+extension+"\n")
        plans.append(dict(kind=k,seed=s,base=online.digest(base),model=online.digest(model),
                          sha256=online.digest(cfg),extension=extension))
    write(OUT/"plans.csv",plans)


def run(name,seed,kind,summary=True):
    cfg=RAW/f"plans/{seed}/{kind}.txt"
    model=OUT/f"models/{seed}/{kind}.txt"
    w=WINDOWS[name]
    job=online.request(w,kind,*length(w),cfg.parent)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    identity,=[r for r in read(OUT/"plans.csv") if r["kind"]==kind and int(r["seed"])==seed]
    assert identity["model"]==job["sha256"][str(model)]
    assert identity["sha256"]==job["sha256"][str(cfg)]
    r=online.run(job,"timeline_live",summary)
    r.update(name=name,seed=seed,model_sha256=identity["sha256"])
    stats=lambda k:r.get("learned_tl_"+k,0)
    assert stats("lookups")>0
    assert stats("lookups")==stats("miss")+stats("hits")
    assert stats("hits")==stats("busy")+stats("drops")+stats("updates")
    return r


def execute(tasks,limit):
    # Historical elapsed host time affects the order of launches only.
    prior=[r for f in (COMPACT/"training_live.csv",COMPACT/"live.csv",
                       COMPACT.parent/"compact_extra/live.csv") for r in read(f)]
    def duration(r):
        folder=ROOT/r["run"]
        return (folder/"complete.json").stat().st_mtime-(folder/"request.json").stat().st_mtime
    cost={r["name"]:duration(r) for r in prior if int(r["seed"])==SEEDS[0]}
    ordered=sorted(set(tasks),key=lambda t:(-cost[t[0]],t[1],t[2]))
    work=[(*t,False) for t in ordered]
    results={}
    with ThreadPoolExecutor(limit) as pool:
        for i,(args,r) in enumerate(paced(pool,run,work,limit),1):
            results[args[:3]]=r
            print(i,"/",len(work),*args[:3],int(r["cycles"]),"cycles",
                  r.get("learned_tl_updates",0),"updates",flush=True)
    return results


def screen(jobs):
    build()
    data=execute(product(TRAIN,SEEDS,MODELS),jobs)
    base={(r["name"],int(r["seed"])):r for r in read(COMPACT/"training_live.csv")}
    cost=read(OUT/"selected.csv")
    details=[]
    summary=[]
    for k in MODELS:
        gains=[]
        for s in SEEDS:
            ratios=[]
            for n in TRAIN:
                r=data[n,s,k]
                old=base[n,s]
                assert int(old["roi_insts"])==r["roi_insts"]
                ratio=float(old["cycles"])/r["cycles"]
                ratios.append(ratio)
                row=dict(kind=k,seed=s,name=n,run=r["run"],model_sha256=r["model_sha256"],
                         cycles=r["cycles"],prior_cycles=old["cycles"],ipc=r["ipc"],
                         change_pct=(ratio-1)*100)
                row.update({key.replace("learned_",""):v for key,v in r.items()
                            if key.startswith("learned_tl_")})
                details.append(row)
            gains.append(geometric_mean(ratios))
        c=next(r for r in cost if r["kind"]==k)
        summary.append(dict(kind=k,geomean_pct=100*(geometric_mean(gains)-1),sd_pp=100*stdev(gains),
                            cycles=int(c["cycles"]),macs=int(c["macs"]),
                            network_bytes=sum(int(c[a+"_bytes"]) for a in ("image","state","scratch")),
                            **{n:100*(geometric_mean(float(base[n,s]["cycles"])/data[n,s,k]["cycles"]
                                                    for s in SEEDS)-1) for n in TRAIN}))
    winner=max(summary,key=lambda r:(r["geomean_pct"],-r["cycles"],-r["network_bytes"]))
    for r in summary:
        r["chosen"]=int(r["kind"]==winner["kind"])
    write(OUT/"screen_runs.csv",details)
    write(OUT/"screen.csv",summary)
    print("Development winner",winner,flush=True)


def selected():
    result,=[r["kind"] for r in read(OUT/"screen.csv") if int(r["chosen"])]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["plans","screen","evaluate","all"])
    p.add_argument("--jobs",type=int,required=True)
    args=p.parse_args()
    setup()
    if args.stage=="plans":
        build()
    if args.stage in ("screen","all"):
        screen(args.jobs)
    if args.stage in ("evaluate","all"):
        execute(list(product(TEST,SEEDS,[selected()]))+list(product(FOCUS,SEEDS,MODELS)),args.jobs)
