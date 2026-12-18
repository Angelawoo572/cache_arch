"""Select timing-aware Gate A and fit alternative hop scorers on early inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from math import ceil
import os
import subprocess
from statistics import mean,stdev
import numpy as np
from retain_nets import train, predict, cost, KINDS, FIXED
from retain_export import export, scores
from retain_runs import config, IMAGES, OUT, RAW, SEEDS, TRAIN, online, installed, read
from retain_memory import TRACES
from path_data import parts, read_config, FIELDS, storage
from temporal_fit import INVALID, HORIZON, fit, score, pack, target, cuts

WIDTH=(2,4,8)
STEPS=(48,128)
RATE=(.01,.04)
LOSSES=("timely","dual")
DIMS=(6,9)


def select_retention():
    # Re-normalize all retention trials together. The earlier sweeps each
    # used their own envelope. Retain the old table as an eligible fallback.
    keys=[n+"_reach_"+str(d) for n in TRAIN for d in (21,51)]
    variants={}
    for group,path in (("rank","memory_selection.csv"),("neural","alternate_selection.csv")):
        for r in read(OUT/path):
            arm=group if r["arm"]!="legacy" else "memo"
            variants[r["arm"]]=dict(name=r["arm"],arm=arm,extra_bytes=int(r["extra_bytes"]),
                                    exported=int(r["selected"]) if arm!="memo" else 1,
                                    **{k:int(r[k]) for k in keys})
    for row in variants.values():
        row["quality"]=mean(row[k]/max(1,max(r[k] for r in variants.values())) for k in keys)
    best=max((r for r in variants.values() if r["exported"]),
             key=lambda r:(r["quality"],-r["extra_bytes"]))
    for r in variants.values():
        r["chosen"]=int(r is best)
    online.write(OUT/"retention.csv",list(variants.values()))
    print("Retained",best)


def probe(n,policy):
    cfg=read_config()
    path=RAW/(n+"_"+policy+".bin")
    args=[cfg["slots"],cfg["rate"],HORIZON,cfg["bits"],cfg["length"],cfg["start"],cfg["age"]]
    env=dict(os.environ)
    env.pop("RETAIN_IMAGE",None)
    if policy in IMAGES:
        env["RETAIN_IMAGE"]=str(OUT/IMAGES[policy])
    msg=subprocess.check_output([RAW/"queries",TRACES/n/"trace.bin",path,*map(str,args)],env=env)
    rows=np.fromfile(path,"<u8").reshape(-1,cfg["length"],21)
    assert len(rows)==json.loads(msg)["hits"]
    return rows


def generate(policy):
    for n in TRAIN:
        x=probe(n,policy)
        for key,z in zip(("fit","val"),parts(n,x)):
            np.save(RAW/(n+"_"+key+".npy"),z)
            print(n,key,len(z),int(target(z,21).sum()),int(target(z,51).sum()))


def dataset(key):
    rows=[]
    for i,n in enumerate(TRAIN):
        a=np.load(RAW/(n+"_"+key+".npy"))
        assert np.all(a[:,0,12]>0)
        keep=(a[:,:,2]!=INVALID)&(a[:,:,2]!=0)
        a[:,:,2][keep]+=np.uint64(i<<32)
        rows.append(a)
    return np.concatenate(rows),np.repeat(np.arange(len(TRAIN)),[len(a) for a in rows])


def gate_input(x,dim):
    ix=list(range(6))+([11,12,13] if dim==9 else [])
    return x[:,0,7:][:,ix]


def labels(x,delay,loss,gate=False):
    a=target(x,delay)
    b=target(x,delay+30)
    if gate:
        a,b=a.any(1),b.any(1)
    return a.astype(float) if loss=="timely" else (a.astype(float)+b)*.5


def gate_trial(job):
    dim,h,epochs,lr,loss,seed=job
    x,g=dataset("fit")
    v,q=dataset("val")
    y=labels(x,21,loss,True)
    wt=1/np.bincount(g)[g]
    gate=fit(gate_input(x,dim),y,wt,h,np.random.default_rng(seed),epochs,lr)
    z=score(gate,gate_input(v,dim))
    y=labels(v,21,"dual",True)
    stats=[]
    for c in cuts(z):
        p=z>=c
        terms=[]
        for i in range(len(TRAIN)):
            mask=q==i
            terms.append(2*y[mask & p].sum()/max(1,p[mask].sum()+y[mask].sum()))
        stats.append((mean(terms),-int(p.sum()),int(c)))
    f1,neg,c=max(stats)
    return dict(dim=dim,h=h,epochs=epochs,lr=lr,loss=loss,seed=seed,calibration=f1,grants=-neg,
                offered=len(z),cut=c,macs=(dim+1)*h,cycles=3+ceil(dim*h/32)+ceil(h/32)),gate


def gate_sweep(pool):
    trials={}
    for row,net in pool.map(gate_trial,product(DIMS,WIDTH,STEPS,RATE,LOSSES,SEEDS)):
        hp=tuple(row[k] for k in ("dim","h","epochs","lr","loss"))
        trials.setdefault(hp,[]).append((row,net))
    def quality(hp):
        group=trials[hp]
        return mean(r["calibration"] for r,_ in group),-group[0][0]["cycles"],-group[0][0]["macs"]
    choice=max(trials,key=quality)
    for hp,group in trials.items():
        for r,_ in group:
            r.update(chosen=int(hp==choice),mean_score=quality(hp)[0])
    online.write(OUT/"gate.csv",[r for group in trials.values() for r,_ in group])
    for r,net in trials[choice]:
        np.savez(RAW/("gate"+str(r["seed"])+".npz"),*net,dim=r["dim"],cycles=r["cycles"])
    print("Gate",choice,quality(choice))

def gate_model(seed):
    z=np.load(RAW/("gate"+str(seed)+".npz"))
    return tuple(z["arr_"+str(i)] for i in range(3)),int(z["dim"]),int(z["cycles"])


def best(group,rank,ds,spacing,gate):
    x,tags=group
    valid=x[:,:,2]!=INVALID
    rank=np.where(valid,rank,-np.inf)
    pos=np.argsort(np.argsort(-rank,axis=1,kind="stable"),axis=1)
    due=ds[:,None]+spacing*pos
    fast=target(x,due)
    slow=target(x,due+30)
    truth=target(x,21)
    ids=x[:,:,2]
    masks=[tags==i for i in range(len(TRAIN))]
    cap=[len(np.unique(ids[truth & m[:,None]])) for m in masks]
    winner=(-1,)
    for k,ga,rb in product(range(1,x.shape[1]+1),cuts(gate),cuts(rank[valid])):
        admit=gate>=ga
        use=admit[:,None] & valid & (rank>=rb) & (pos<k)
        n=int(use.sum())
        stats=[]
        for m,d in zip(masks,cap):
            pick=use & m[:,None]
            hits=[len(np.unique(ids[pick & y])) for y in (fast,slow)]
            f=sum(hits)/max(1,int(pick.sum())+d)
            stats.append((f,*hits,int(pick.sum())))
        criterion=(sum(a[0] for a in stats)/len(TRAIN),-n,-int(admit.sum()),-k)
        if criterion>winner:
            winner=criterion
            result=dict(calibration=winner[0],degree=k,gate_cut=int(ga),rank_cut=float(rb),
                        grants=int(admit.sum()),proposals=n,hit=sum(a[1] for a in stats),
                        miss=sum(a[2] for a in stats))
            for name,(f,h,b,p) in zip(TRAIN,stats):
                result.update({name+"_score":f,name+"_hit":h,name+"_miss":b,name+"_requests":p})
    return result


def timing(kind,h,cycles,x):
    # First launch under no contention, before the extra 30 cycles on a miss.
    n=x[:,0,12].astype(int)
    lookup=2+np.ceil(n/4).astype(int)
    return lookup+cycles+np.array([0]+[cost(kind,h,j)["cycles"] for j in range(1,x.shape[1]+1)])[n]+5


def tokens(x):
    return x[:,:,7:].astype(np.uint8)


def inference(net,x):
    return scores(net,tokens(x)) if net.kind in FIXED else predict(net,tokens(x))


def rank_trial(job):
    kind,h,epochs,lr,loss,seed=job
    gate,dim,cycles=gate_model(seed)
    x,g=dataset("fit")
    v,q=dataset("val")
    valid=x[:,:,2]!=INVALID
    weight=valid/np.maximum(1,np.bincount(g,weights=valid.sum(1))[g])[:,None]
    y=labels(x,timing(kind,h,cycles,x)[:,None],loss)
    net=train(kind,h,tokens(x),y,weight,seed,epochs,lr)
    z=inference(net,v)
    act=score(gate,gate_input(v,dim))
    delay=timing(kind,h,cycles,v)
    spacing=int(installed(seed,"b_only").read_text().split()[11])
    params=best((v,q),z,delay,spacing,act)
    c=cost(kind,h,x.shape[1])
    if kind not in FIXED:
        c["image_bytes"]+=6
    row=dict(kind=kind,h=h,epochs=epochs,lr=lr,loss=loss,seed=seed,gate_dim=dim,
             gate_h=len(gate[1]),full_delay=3+cycles+c["cycles"]+5,
             **c,**params)
    return row,net


def sweep(pool,arms):
    cfg=read_config()
    jobs=list(product(arms,WIDTH,STEPS,RATE,LOSSES,SEEDS))
    print("Training",len(jobs),"fits")
    trials={}
    for i,(r,m) in enumerate(pool.map(rank_trial,jobs)):
        hp=tuple(r[k] for k in ("kind","h","epochs","lr","loss"))
        trials.setdefault(hp,[]).append((r,m))
        if (i+1)%60==0:
            print(i+1,"/",len(jobs),hp[0],flush=True)
    out=[]
    for kind in arms:
        options=[k for k in trials if k[0]==kind]
        for key in options:
            group=trials[key]
            assert len(group)==len(SEEDS)
            values=[r["calibration"] for r,m in group]
            for r,m in group:
                r.update(mean_score=mean(values),sd_score=stdev(values))
        def quality(key):
            r=trials[key][0][0]
            return r["mean_score"],-r["full_delay"],-r["macs"],-r["image_bytes"]
        selected=max(options,key=quality)
        print(selected,quality(selected))
        for key in options:
            for r,m in trials[key]:
                r.update(chosen=int(key==selected))
                if key!=selected: continue
                out.append(r)
                s=r["seed"]
                folder=OUT/"models"/str(s)
                folder.mkdir(parents=True,exist_ok=True)
                if kind in FIXED:
                    gate,dim,_=gate_model(s)
                    spec=" ".join(str(cfg[k]) for k in FIELDS)
                    text=f"{spec} {r['degree']} {int(dim==9)}\n"+pack(gate,r["gate_cut"])
                    text+=export(m,int(r["rank_cut"]))
                    (folder/(kind+".txt")).write_text(text)
                np.savez(RAW/(kind+str(s)+".npz"),**m.params)
    online.write(OUT/"sweep.csv",[r for group in trials.values() for r,_ in group])
    online.write(OUT/"selected.csv",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=12)
    p.add_argument("--arms",nargs="+",default=KINDS)
    a=p.parse_args()
    select_retention()
    generate(config())
    with ProcessPoolExecutor(a.jobs) as pool:
        gate_sweep(pool)
        sweep(pool,a.arms)
