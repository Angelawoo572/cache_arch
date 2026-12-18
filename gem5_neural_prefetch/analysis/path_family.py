"""Compare path encoders on identical stored paths with the same Gate A."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import csv
from math import ceil
from statistics import mean
import numpy as np
from online_runs import write
from path_data import RAW, OUT, EVAL, read_config, TRAIN
from path_fit import data, labels, first, distinct, ARMS
from temporal_fit import score, target, INVALID
from temporal_trials import SEEDS
from transfer_trials import installed
from path_encoders import KINDS, cost, fit, logits


def image(arm,seed):
    it=iter(map(int,(OUT/"models"/str(seed)/(arm+".txt")).read_text().split()))
    cfg=[next(it) for _ in range(7)]
    nets=[]
    for d in [6,14]:
        h,cut=next(it),next(it)
        raw=np.array([[next(it) for _ in range(d+2)] for _ in range(h)])
        nets.append(((raw[:,2:].T,raw[:,0],raw[:,1]),cut))
    assert next(it,None) is None
    return cfg,nets


def features(x):
    return np.where((x[:,:,2]!=INVALID)[:,:,None],x[:,:,7:]/15,0.).astype("f")


def average_precision(y,s):
    if not y.sum():
        return ""
    order=np.argsort(-s,kind="stable")
    ranks=np.r_[s[order][1:]!=s[order][:-1],True]
    hits=np.cumsum(y[order])[ranks]
    return np.sum(np.diff(np.r_[0,hits])*hits/(np.flatnonzero(ranks)+1))/hits[-1]


def evaluate(name,x,job,model,cut=None):
    kind,h,arm,seed,steps,lr=job
    cfg,((gate,gc),_)=image(arm,seed)
    length=cfg[2]
    resources=cost(kind,h,length)
    n=x[:,0,12].astype(int)
    g=len(gate[1])
    delay=first(g,2,n).astype("u8")[:,None]
    spacing=int(installed(seed,"b_only").read_text().split()[11])
    charged=2+ceil(length/4)+3+ceil(6*g/32)+ceil(g/32)+resources["cycles"]+5
    valid,y,_=labels(x,arm,delay)
    scores=logits(model,features(x))
    assert np.isfinite(scores[valid]).all()
    allow=score(gate,x[:,0,7:13])>=gc
    active=allow[:,None]&valid
    pos=np.argsort(np.argsort(-scores,axis=1,kind="stable"),axis=1)
    step=(pos*spacing).astype("u8")
    eq=target(x,delay+step)
    ontime=target(x,charged+step)
    _,_,base=distinct(x,y,arm)
    rank2=active&(pos<2)
    # Always compute the same two-slot diagnostic, including for four-output models.
    d2,_,_=distinct(x,rank2&eq,arm)
    charged2,_,_=distinct(x,rank2&ontime,arm)
    best=(-1,)
    for threshold in [cut] if cut is not None else np.unique(np.quantile(
            scores[valid],[0,.1,.25,.5,.75,.9],method="nearest")):
        take=active&(pos<cfg[-1])&(scores>=threshold)
        count=int(take.sum())
        k,stall,utility=distinct(x,take&ontime,arm)
        p=k/max(1,count)
        r=utility/max(1,base)
        f=2*p*r/max(p+r,1.e-9)
        if (f,-count)>best:
            best=f,-count
            row=dict(name=name,kind=kind,h=h,arm=arm,seed=seed,steps=steps,lr=lr,
                     cut=float(threshold),**resources,first=charged,queries=len(x),
                     scored=int(allow.sum()),ap=average_precision(y[active],scores[active]),
                     fixed_count=int(rank2.sum()),equal_two=d2,charged_two=charged2,
                     sends=count,distinct=k,pending=stall,precision=p,recall=r,f1=f)
    return row


def train(job):
    kind,h,arm,seed,steps,lr=job
    x=data("fit")
    gate=image(arm,seed)[1][0][0]
    delay=first(len(gate[1]),2,x[:,0,12].astype(int))[:,None].astype("u8")
    valid,y,wt=labels(x,arm,delay)
    model=fit(kind,h,features(x),y,wt*valid,seed,steps,lr)
    return evaluate("early",data("val"),job,model),model


def main(jobs):
    with (OUT/"selected.csv").open() as f:
        policy={r["arm"]:r for r in csv.DictReader(f)}
    tasks=[(k,h,a,s,int(policy[a]["steps"]),lr)
           for k,h,a,s,lr in product(KINDS,(2,4,8),ARMS,SEEDS,(.01,.04))]
    print("encoder fits",len(tasks))
    with ProcessPoolExecutor(jobs) as pool:
        trials=list(pool.map(train,tasks))
    write(OUT/"encoder_sweep.csv",[r for r,_ in trials])
    selected=[]
    for k,a in product(KINDS,ARMS):
        group={}
        for job,(row,m) in zip(tasks,trials):
            kind,h,arm,seed,steps,lr=job
            if (kind,arm)==(k,a):
                group.setdefault((h,lr),[]).append((job,row,m))
        picked=max(group.values(),key=lambda g:(mean(t[1]["f1"] for t in g),-g[0][1]["macs"]))
        print(k,a,picked[0][0][1],round(mean(t[1]["f1"] for t in picked),4))
        selected.extend(picked)
    write(OUT/"encoder_selected.csv",[r for _,r,_ in selected])
    result=[]
    for name in EVAL:
        x=np.load(RAW/(name+"_eval.npy"))
        for job,row,model in selected:
            result.append(evaluate(name,x,job,model,row["cut"]))
    write(OUT/"encoder_test.csv",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=6)
    main(p.parse_args().jobs)
