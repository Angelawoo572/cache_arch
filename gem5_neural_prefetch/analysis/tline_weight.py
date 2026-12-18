"""Isolate the effect of ROB-head weighting in the selected TCN recipe.

The family and deployment choice stay locked. Compare the same marginal label
with and without positive-class waiting weights, with separate recalibration.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, stdev
import shutil

from batch_slots import paced
from tline_live import ROOT, OUT, RAW, TRAIN, COMPACT, SEEDS, WINDOWS, length, plan
from tline_live import selected, setup, online, read, write, run


def train():
    from tline_fit import fit
    data=[]
    for r in read(OUT/"selected.csv"):
        if r["kind"]!=selected():
            continue
        assert r["label"]=="stall"
        k,s=r["kind"],int(r["seed"])
        params=(k,int(r["width"]),int(r["history"]),"marginal",
                int(r["steps"]),float(r["rate"]),s,"all")
        q=fit(params)
        model=OUT/f"models/{s}/unweighted.txt"
        shutil.copyfile(RAW/"fit"/q["file"],model)
        cfg=RAW/f"plans/{s}/unweighted.txt"
        original=(cfg.parent/f"{k}.txt").read_text().splitlines()
        extra=original[-1].split()
        extra[1]=str(model.relative_to(ROOT))
        extra[-2:]=[str(q["cut"]),str(q["degree"])]
        assert original[:-1]==plan(s).read_text().splitlines()
        cfg.write_text("\n".join(original[:-1]+[" ".join(extra)])+"\n")
        data.append(dict(**q,model=online.digest(model),sha256=online.digest(cfg)))
    write(OUT/"unweighted.csv",data)


def control(n,s):
    ref,=[r for r in read(OUT/"unweighted.csv") if int(r["seed"])==s]
    f=RAW/f"plans/{s}/unweighted.txt"
    w=WINDOWS[n]
    job=online.request(w,"unweighted",*length(w),f.parent)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    assert job["sha256"][str(f)]==ref["sha256"]
    assert job["sha256"][str(OUT/f"models/{s}/unweighted.txt")]==ref["model"]
    return online.run(job,"timeline_weight")


def compare(jobs):
    original={(r["name"],int(r["seed"])):r for r in read(COMPACT/"training_live.csv")}
    tasks=list(product(TRAIN,SEEDS))
    data={}
    with ThreadPoolExecutor(jobs) as pool:
        for i,(key,r) in enumerate(paced(pool,control,tasks,jobs),1):
            data[key]=r
            print(i,"/",len(tasks),*key,int(r["cycles"]),flush=True)
    details=[]
    for n,s in tasks:
        a=run(n,s,selected())
        b=data[n,s]
        assert a["window"]==b["window"] and a["roi_insts"]==b["roi_insts"]
        assert a["load_commits"]==b["load_commits"]
        row=dict(name=n,seed=s,change_pct=100*(b["cycles"]/a["cycles"]-1),
                 prior_cycles=original[n,s]["cycles"])
        for arm,u in (("weighted",a),("unweighted",b)):
            for key in ("cycles","ipc","rob_pending","learned_tl_updates","learned_tl_grants","run"):
                row[arm+"_"+key]=u.get(key,0)
        details.append(row)
    write(OUT/"weight_runs.csv",details)
    table=[]
    for n in (*TRAIN,"all"):
        subset=[r for r in details if r["name"]==n or n=="all"]
        delta=[geometric_mean(1+r["change_pct"]/100 for r in subset if r["seed"]==s)
               for s in SEEDS]
        table.append(dict(name=n,weighted_vs_unweighted_pct=100*(geometric_mean(delta)-1),
                          sd_pp=100*stdev(delta),fits_faster=sum(v>1 for v in delta),
                          pending_saved=sum(r["unweighted_rob_pending"]-r["weighted_rob_pending"]
                                            for r in subset)/len(SEEDS)))
    write(OUT/"weight.csv",table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--fit",action="store_true")
    args=p.parse_args()
    setup()
    if args.fit:
        train()
    else:
        compare(args.jobs)
