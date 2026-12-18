"""Calibrate the path memory on the two early traces. Only use test inputs for reporting."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import csv
import json
import subprocess
from math import ceil

import numpy as np
from path_inputs import OUT, RAW, TRACES, FRESH
from temporal_trials import TRAIN, TEST, NATIVE, SMALL
from temporal_fit import target, HORIZON, INVALID
from online_runs import write

EVAL = [*TEST, *NATIVE, *SMALL, *FRESH]
FIELDS = ("slots", "bits", "length", "start", "rate", "age")
# Keep the prior 9,540-byte packed budget including two maximum-width models.
BUDGET = 9540


def storage(c):
    n = c["length"]
    row = 108+n*(c["bits"]+8)
    memory = row*c["slots"]
    writes = 8*(row+33+(c["slots"]-1).bit_length())
    training = (c["start"]+n)*133+3*64+2
    snapshots = 8*(229+n*(42+14*4))
    return dict(row_bits=row, table_bytes=ceil(memory/8), state_bytes=ceil(
        (memory+writes+training+snapshots)/8), total_bytes=ceil(
        (memory+writes+training+snapshots)/8)+216)


def rows(name, cfg):
    path = RAW / (name+"_"+"_".join(str(cfg[k]) for k in FIELDS)+".bin")
    args = [cfg["slots"], cfg["rate"], HORIZON, cfg["bits"], cfg["length"],
            cfg["start"], cfg["age"]]
    meta = json.loads(subprocess.check_output([RAW/"probe", TRACES/name/"trace.bin", path,
                                               *map(str,args)]))
    x = np.fromfile(path, "<u8").reshape(-1, cfg["length"], 21)
    path.unlink()
    assert len(x) == meta["hits"]
    return x, meta


def parts(name, x):
    trace = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1,10)
    split = trace[len(trace)*3//4,4]
    t = x[:,0,1]
    train = x[(t+HORIZON < split) & (x[:,0,0] <= len(trace)*3//4)]
    valid = x[(t >= split) & (t+HORIZON < trace[-1,4])]
    return train, valid


def opportunities(x):
    ok = target(x, 28)
    ids, first = np.unique(x[:,:,2][ok],return_index=True)
    return len(ids), int(x[:,:,6][ok][first].sum())


def assess(config):
    data = dict(config, **storage(config))
    for name in TRAIN:
        x, stats = rows(name, config)
        train, valid = parts(name,x)
        n, pending = opportunities(valid)
        data.update({name+'_'+k:v for k,v in
                     dict(**stats, train=len(train), valid=len(valid), reach=n, pending=pending).items()})
    return data


def read_config():
    with (OUT/"geometry.csv").open() as f:
        best, = [r for r in csv.DictReader(f) if r["chosen"]=="1"]
    return {k:int(best[k]) for k in FIELDS}


def select(jobs):
    grid = product((64,128,256), (16,18,22), (2,4,6,8), (1,2,4), (1,8,64), (0,20,24,28))
    grid = [dict(zip(FIELDS,t)) for t in grid]
    grid = [g for g in grid if storage(g)["total_bytes"] <= BUDGET]
    print("geometry trials",len(grid))
    with ProcessPoolExecutor(jobs) as pool:
        trials = list(pool.map(assess,grid))
    peaks = {name:max(t[name+"_reach"] for t in trials) for name in TRAIN}
    print("early peaks",peaks)
    for t in trials:
        t["utility"] = np.mean([t[n+"_reach"]/max(1,peaks[n]) for n in TRAIN])
    best = max(trials,key=lambda t:(t["utility"],-t["total_bytes"],t["rate"]))
    for t in trials:
        t["chosen"] = int(t is best)
    write(OUT / "geometry.csv",trials)
    print("memory",best)
    cfg = read_config()
    for name in TRAIN:
        x,_ = rows(name,cfg)
        for label, block in zip(("fit","val"),parts(name,x)):
            np.save(RAW/(name+"_"+label+".npy"),block)


def heldout():
    cfg = read_config()
    summary = []
    for name in EVAL:
        x, stats = rows(name,cfg)
        np.save(RAW/(name+"_eval.npy"),x)
        n, pending = opportunities(x)
        print(name,len(x),n,pending)
        summary.append(dict(name=name,**stats,distinct=n,pending=pending))
    write(OUT / "capacity.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=10)
    p.add_argument("--heldout",action="store_true")
    opt=p.parse_args()
    if opt.heldout:
        heldout()
    else:
        select(opt.jobs)
