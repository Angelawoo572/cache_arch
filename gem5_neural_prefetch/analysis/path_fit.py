"""Freeze the hardware policy on early windows, leaving held-out traces unopened."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import ceil
from statistics import mean
import argparse
import numpy as np

from path_data import RAW, OUT, FIELDS, read_config, storage, TRAIN
from temporal_trials import SEEDS
from temporal_fit import fit, pack, score, target, cuts, INVALID
from online_runs import write
from transfer_trials import installed

ARMS = ("path_time","path_rob")
WIDTHS = (2,4,8)


def data(part):
    groups=[np.load(RAW/(n+"_"+part+".npy")) for n in TRAIN]
    for i, x in enumerate(groups):
        mask=(x[:,:,2]!=INVALID) & (x[:,:,2]!=0)
        x[:,:,2][mask]+=np.uint64(i<<32)
    return np.concatenate(groups)


def first(g,h,n):
    return (2+np.ceil(n/4).astype(int)+3+ceil(6*g/32)+ceil(g/32)
            +3+np.ceil(14*h*n/32).astype(int)+np.ceil(h*n/32).astype(int)+5)


def labels(x,arm,delay):
    valid = x[:,:,2]!=INVALID
    y = target(x,delay)
    weight = np.ones(y.shape)
    if arm=="path_rob":
        weight += y*np.log2(1.+x[:,:,6])
    return valid,y,weight


def distinct(rows,mask,arm):
    keys,index=np.unique(rows[:,:,2][mask],return_index=True)
    pending=rows[:,:,6][mask][index]
    utility=len(keys)
    if arm=="path_rob":utility+=np.log2(1.+pending).sum()
    return len(keys),int(pending.sum()),utility


def train(job):
    arm,seed,g,h,steps,lr=job
    train=data("fit")
    val=data("val")
    rng=np.random.default_rng(seed)
    length=val.shape[1]
    def delays(x):
        return first(g,h,x[:,0,12].astype(int))[:,None].astype(np.uint64)
    valid,y,wt=labels(train,arm,delays(train))
    gate=fit(train[:,0,7:13],y.any(1),wt.max(1),g,rng,steps,lr)
    net=fit(train[:,:,7:][valid],y[valid],wt[valid],h,rng,steps,lr)
    gc=score(gate,val[:,0,7:13])
    rank=score(net,val[:,:,7:])
    eligible=val[:,:,2]!=INVALID
    rank[~eligible]=-2**30
    pos=np.argsort(np.argsort(-rank,axis=1,kind="stable"),axis=1)
    spacing=int(installed(seed,"b_only").read_text().split()[11])
    timely=target(val,delays(val)+(spacing*pos).astype(np.uint64))
    # Use the same reach denominator for all widths. Allow the cheapest
    # candidate implementation to determine the reference delay.
    common=first(min(WIDTHS),min(WIDTHS),val[:,0,12].astype(int))[:,None]
    _,_,available=distinct(val,target(val,common.astype(np.uint64)),arm)
    best=(-1,)
    gatecuts=cuts(gc)
    rankcuts=cuts(rank[eligible])
    for deg,a,b in product(range(1,length+1),gatecuts,rankcuts):
        admitted=gc>=a
        picks=(rank>=b)&(pos<deg)&admitted[:,None]&eligible
        count=int(picks.sum())
        n,pending,utility=distinct(val,picks&timely,arm)
        precision=n/max(count,1)
        recall=utility/max(available,1)
        f1=2*precision*recall/max(precision+recall,1.e-9)
        key=f1,-count,-admitted.sum(),-deg
        if key>best:
            best=key
            match=dict(degree=deg,gate_cut=a,rank_cut=b,grants=int(admitted.sum()),proposals=count,
                       distinct=n,pending=pending,precision=precision,recall=recall,f1=f1)
    return dict(arm=arm,seed=seed,gate=g,rank=h,steps=steps,lr=lr,
                gate_macs=7*g,rank_macs=15*h*length,cycles=int(first(g,h,length)),
                **match),gate,net


def main(jobs):
    cfg=read_config()
    grid=list(product(WIDTHS,WIDTHS,(48,128),(.01,.04)))
    tasks=[(arm,s,*hp) for arm,s,hp in product(ARMS,SEEDS,grid)]
    print("training",len(tasks),"fit and calibration",len(data("fit")),len(data("val")))
    with ProcessPoolExecutor(jobs) as pool:
        results=list(pool.map(train,tasks))
    write(OUT/"fits.csv",[r for r,_,_ in results])
    picked=[]
    for arm in ARMS:
        by_config={}
        for r,gate,net in results:
            if r["arm"]==arm:
                hp=tuple(r[k] for k in ("gate","rank","steps","lr"))
                by_config.setdefault(hp,[]).append((r,gate,net))
        chosen=max(by_config.values(),key=lambda group:(
            mean(r["f1"] for r,_,_ in group),-group[0][0]["cycles"],-group[0][0]["rank_macs"]))
        print(arm,chosen[0][0])
        for r,gate,net in chosen:
            image=" ".join(str(cfg[k]) for k in FIELDS)+" "+str(r["degree"])+"\n"
            image+=pack(gate,r["gate_cut"])+pack(net,r["rank_cut"])
            path=OUT/"models"/str(r["seed"])/(arm+".txt")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(image)
            picked.append(dict(r,packed_bytes=storage(cfg)["state_bytes"]+9*r["gate"]+17*r["rank"]+8))
    write(OUT/"selected.csv",picked)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=6)
    main(p.parse_args().jobs)
