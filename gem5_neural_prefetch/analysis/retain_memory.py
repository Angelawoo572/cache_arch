"""Learn which path to keep before a direct-mapped collision.

The compact model is a sum of integer log-likelihood ratios. It evaluates
per completed candidate on the commit side. It never consumes query MACs.
The old address priority resolves all equal-score collisions.

Train on the three early inputs only. For an insertion in the first half,
look for the next source miss within a quarter of the trace in loads and
count distinct timely residual addresses this path would offer at that miss.
The entire label horizon must fit before the three-quarter split. The last
quarter is reserved for validation at the actual table size.
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import ceil
from statistics import mean

import numpy as np
from online_runs import write
from path_data import FIELDS, read_config, storage, target, parts, HORIZON
from relay_fit import TRAIN
from relay_inputs import ROOT, TRACES

OUT = ROOT/"measurement/brain/retain"
RAW = ROOT/"raw/brain/retain"
# Service assumptions from the previous full-path handoff and the 30-cycle
# additional miss penalty. Both are used for validation, independent of fit.
DELAYS = (21, 51)
FEATURES = ("source", "spacing", "length", "terminal", "first", "peak",
            "distance", "same_page")


def compile_probes():
    for source, exe in (("retain_probe","offers"), ("temporal_probe","queries")):
        subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra",
                        ROOT/"analysis"/(source+".cc"), "-o", RAW/exe], check=True)


def offers(name, cfg):
    image = RAW/(name+".offers")
    geometry = " ".join(str(cfg[k]) for k in FIELDS)
    subprocess.run([RAW/"offers", TRACES/name/"trace.bin", image, geometry,
                    str(HORIZON), *map(str,DELAYS)], check=True)
    a = np.fromfile(image,np.uint8).reshape(-1,11)
    assert len(a) and np.max(a[:,:8])<16 and np.all(a[:,10]<=a[:,9])
    assert np.all(a[:,9]<=a[:,2]) and np.all(a[:,8]<=1)
    return a


def fit(groups, n, delay, cfg):
    # Bernoulli credit per possible hop means that retaining a path with
    # three useful destinations can be worth more than retaining just one.
    x = np.concatenate([g[:,:n] for g in groups])
    credit = np.concatenate([g[:,9+DELAYS.index(delay)] for g in groups])/cfg["length"]
    weights = np.concatenate([np.full(len(g),1/len(g)) for g in groups])
    # Equal input weight, rescaled to a total of one count per observation.
    weights *= len(x)/len(groups)
    tables = []
    for column in x.T:
        yes = 1 + np.bincount(column,weights*credit,minlength=16)
        no = 1 + np.bincount(column,weights*(1-credit),minlength=16)
        ratio = np.log(yes/yes.sum())-np.log(no/no.sum())
        ratio[yes+no==2] = 0
        tables.append(ratio)
    lut = np.array(tables)
    values = np.rint(127*lut/max(1e-12,abs(lut).max())).astype(int)
    sums = values[np.arange(n),x].sum(axis=1)
    order = np.argsort(sums,kind="stable")
    return values, sums[order], np.cumsum(weights[order])


def image(path, fit_data, bits):
    # Equal-mass bin boundaries, preserving tied scores. Strict greater-than
    # agrees with the C++ parallel threshold comparisons.
    values, sums, mass = fit_data
    q = np.arange(1,2**bits)/(2**bits)
    cuts = sums[np.searchsorted(mass,mass[-1]*q)]
    rows = [[len(values),bits],*values,cuts]
    path.write_text("".join(" ".join(map(str,r))+"\n" for r in rows))
    return values,cuts


def verify(name, rows, model, path):
    lut,cuts = model
    x = rows[:,:len(lut)]
    rank = np.searchsorted(cuts,lut[np.arange(len(lut)),x].sum(axis=1),side="left")
    result = subprocess.check_output([RAW/"offers","verify",path,RAW/(name+".offers")])
    assert np.array_equal(rank,np.frombuffer(result,np.uint8))
    return len(rank)


def inspect(job):
    cfg,arm,name = job
    data = RAW/(arm+"_"+name+".queries")
    args = [cfg["slots"],cfg["rate"],HORIZON,cfg["bits"],cfg["length"],
            cfg["start"],cfg["age"]]
    env = dict(os.environ)
    env.pop("RETAIN_IMAGE",None)
    if arm!="legacy":
        env["RETAIN_IMAGE"] = str(RAW/(arm+".txt"))
    out = subprocess.check_output([RAW/"queries",TRACES/name/"trace.bin",data,
                                   *map(str,args)],env=env)
    x = np.fromfile(data,"<u8").reshape(-1,cfg["length"],21)
    data.unlink()
    train,valid = parts(name,x)
    stats = dict(**json.loads(out),train=len(train),valid=len(valid))
    for d in DELAYS:
        stats["reach_"+str(d)] = len(np.unique(valid[:,:,2][target(valid,d)]))
    return arm,{name+"_"+k:v for k,v in stats.items()}


def description(cfg,arm,n,bits,d):
    # One score per resident row and per queued candidate. Signed byte LUT,
    # signed 11-bit boundaries and one set of intermediate table outputs.
    row = (cfg["slots"]+8)*bits
    model = n*16*8+11*(2**bits-1)
    pipe = n*8+(11 if bits else 0)
    extra = ceil((row+model+pipe)/8)
    return dict(arm=arm,**cfg,features=n,score_bits=bits,delay=d,
                write_latency=5 if bits else 3,extra_bytes=extra,
                state_bytes=storage(cfg)["state_bytes"]+extra)


def main(jobs):
    for folder in (RAW,OUT):
        folder.mkdir(parents=True,exist_ok=True)
    compile_probes()
    cfg = read_config()
    with ThreadPoolExecutor(min(len(TRAIN),jobs)) as pool:
        data = list(pool.map(lambda n:offers(n,cfg),TRAIN))
    write(OUT/"memory_training.csv",[
        dict(name=n,offers=len(x),recurring=int(x[:,8].sum()),
             timely_21=int(x[:,9].sum()),timely_51=int(x[:,10].sum()))
        for n,x in zip(TRAIN,data)])
    candidates = {"legacy":description(cfg,"legacy",0,0,0)}
    models = {}
    for n,d in product((4,8),DELAYS):
        fit_data = fit(data,n,d,cfg)
        for bits in (1,2,4):
            arm = f"rank_f{n}_b{bits}_d{d}"
            candidates[arm] = description(cfg,arm,n,bits,d)
            models[arm] = image(RAW/(arm+".txt"),fit_data,bits)
    todo = [(cfg,arm,n) for arm,n in product(candidates,TRAIN)]
    with ThreadPoolExecutor(jobs) as pool:
        for arm,report in pool.map(inspect,todo):
            candidates[arm].update(report)
    trials = list(candidates.values())
    keys = [n+"_reach_"+str(d) for n,d in product(TRAIN,DELAYS)]
    peaks = {k:max(1,max(r[k] for r in trials)) for k in keys}
    for r in trials:
        r["utility"] = mean(r[k]/peaks[k] for k in keys)
    # Always emit the best learned table for the live comparison, even when
    # the unmodified policy wins. The legacy result stays in the same table.
    winner = max(trials[1:],key=lambda r:(r["utility"],-r["extra_bytes"]))
    arm = winner["arm"]
    for r in trials:
        r["selected"] = int(r is winner)
    path = OUT/"memory.txt"
    path.write_bytes((RAW/(arm+".txt")).read_bytes())
    checked = sum(verify(n,x,models[arm],path) for n,x in zip(TRAIN,data))
    write(OUT/"memory_selection.csv",trials)
    print("Retention",arm,"integer scores checked",checked,"extra bytes",winner["extra_bytes"])
    for r in (trials[0],winner):
        print(r["arm"],"utility",round(r["utility"],6),{k:r[k] for k in keys})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=6)
    main(parser.parse_args().jobs)
