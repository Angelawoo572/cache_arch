"""Fit only on development data, with a chronologically later development tail.

The check binary is also the gem5 network. All model choices use its integer
outputs. Labels never enter that binary. No feature uses a future event.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev
import shutil
import subprocess

import torch
import numpy as np

from tline_data import RAW, OUT, TRAIN, samples, write
from tline_net import Net, KINDS, GATED, cost
from compact_live import SEEDS

LABELS=("use","timely","marginal","stall")
ABLATE=("no_order","no_age","no_link","no_pc","no_service","no_distance")
torch.set_num_threads(1)


def transform(a,mode):
    x,c=a["x"],a["c"]
    if mode=="no_age":
        x[:,10:14]=0
        c[:,:,5:7]=0
    elif mode=="no_link":
        x[:,[7,15]]=0
        c[:,:,7]=0
        a["edges"][:,1]=0
    elif mode=="no_pc":
        x[:,[0,1,2,3,14]]=0
        a["edges"][:,0]=0
    elif mode=="no_service":
        x[:,8:10]=0
        c[:,:,4]=0
    elif mode=="no_distance":
        x[:,4:7]=0
        c[:,:,:4]=0
    return a


def valid(a):
    return (a["mask"][:,None]&(1<<np.arange(4)))!=0


def target(a,cycles,label):
    i,t,s,r,m,w=a["y"].transpose(2,0,1)
    y=i>0
    if label!="use":
        y &= (s>0)&(r>0)&(t>=s+cycles+4)
    if label in ("marginal","stall"):
        y &= m>0
    wt=np.ones_like(w,dtype=float)
    if label=="stall":
        wt[y]+=np.log2(1+w[y])
    return y,wt


def train(net,seed,steps,rate,label,cycles,mode):
    rng=np.random.default_rng(seed)
    shuffle=np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    inputs=[]
    for name in TRAIN:
        a=transform(samples(name,0),mode)
        y,wt=target(a,cycles,label)
        data=(a["x"]/15,a["c"]/15,a["edges"],y,wt*valid(a))
        inputs.append([torch.as_tensor(np.ascontiguousarray(q),dtype=torch.long if j==2
                                       else torch.float) for j,q in enumerate(data)])
    p=sum((d[3]*d[4]).sum() for d in inputs)/sum(d[4].sum() for d in inputs)
    loss=torch.nn.BCEWithLogitsLoss(pos_weight=(1-p)/p,reduction="none")
    opt=torch.optim.Adam(net.parameters(),lr=rate)
    # Each input supplies the same number of segments. The first 16 events
    # establish context. Gradient flows through that prefix as well.
    for step in range(steps):
        batch=[]
        for seq in inputs:
            ix=rng.integers(0,len(seq[0])-32+1,(6,1))+np.arange(32)
            if mode=="no_order":
                # Shuffle entire events during training only. The targets and
                # candidate fields move with their events. Keep test time causal.
                ix=shuffle.permuted(ix,axis=1)
            batch.append([q[ix] for q in seq])
        x,c,e,y,w=(torch.cat(z) for z in zip(*batch))
        out=net(x,c,e)
        err=(loss(out,y)*w)[:,16:].sum()/w[:,16:].sum().clamp_min(1)
        opt.zero_grad()
        err.backward()
        opt.step()
    return float(err.detach())


def infer(model,ledger,a):
    inputs=np.column_stack([a["x"],a["c"].reshape(-1,32),a["edges"]])
    p=subprocess.run([RAW/"check",model],input=inputs.tobytes(),capture_output=True,check=True)
    assert list(map(int,p.stderr.split()))==[ledger["macs"],ledger["cycles"]]
    return np.frombuffer(p.stdout,dtype="<i4").reshape(-1,4)


def validate(model,ledger,mode):
    data=[]
    reachable=0
    for j,name in enumerate(TRAIN):
        a=transform(samples(name,1),mode)
        score=infer(model,ledger,a).astype(np.int64)
        score[~valid(a)]=-2**40
        rank=np.argsort(np.argsort(-score,kind="stable"),kind="stable")
        k,t,s,r,m,w=a["y"].transpose(2,0,1)
        key=k.astype(np.int64)+(j<<40)
        ok=(m>0)&(s>0)&(r>0)
        reachable+=len(np.unique(key[ok&(t>=s+21)]))
        hit=ok&(t>=s+4+ledger["cycles"]+rank)
        data.append(np.stack([score,rank,key,hit],-1).reshape(-1,4))
    score,rank,key,hit=np.concatenate(data).T
    items=[]
    for degree in (1,2,3,4):
        which=np.flatnonzero((score>-2**40)&(rank<degree))
        order=which[np.argsort(-score[which],kind="stable")]
        bits=np.zeros(len(order),int)
        used=np.flatnonzero(hit[order])
        _,first=np.unique(key[order[used]],return_index=True)
        bits[used[first]]=1
        gains=bits.cumsum()
        stops=np.r_[np.diff(score[order])!=0,True]
        f1=2*gains/(np.arange(1,len(gains)+1)+reachable)
        i=int(np.argmax(f1*stops))
        items.append(dict(degree=degree,cut=int(score[order[i]]),objective=f1[i],
                          unique=int(gains[i]),grants=i+1,reference=reachable))
    return max(items,key=lambda a:(a["objective"],-a["grants"],-a["degree"]))


def fit(args):
    kind,h,t,label,steps,lr,seed,mode=args
    torch.manual_seed(seed)
    model=RAW/"fit"/("_".join(map(str,args))+".txt")
    ledger=cost(kind,h,t)
    net=Net(kind,h,t)
    loss=train(net,seed,steps,lr,label,ledger["cycles"],mode)
    net.export(model)
    scores=validate(model,ledger,mode)
    return dict(kind=kind,width=h,history=t,label=label,steps=steps,rate=lr,
                seed=seed,inputs=mode,**scores,**ledger,loss=loss,file=model.name)


def best(rows,kind):
    return max((r for r in rows if r["kind"]==kind),
               key=lambda r:(r["objective"],-r["cycles"],-r["image_bytes"]))


def config(row):
    return tuple(row[k] for k in ("kind","width","history","label","steps","rate"))


def main(jobs,ablate):
    (RAW/"fit").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        def sweep(stage,tasks):
            todo=list(dict.fromkeys(tasks))
            results=list(pool.map(fit,todo))
            write(OUT/(stage+".csv"),results)
            print(stage,len(todo),flush=True)
            return results

        shape=sweep("shape",((k,h,t,"marginal",96,.02,SEEDS[0],"all")
                           for k in KINDS for h in (2,4,8)
                           for t in ((16,) if k in GATED+("mlp",) else (4,8,16))))
        choose=[config(best(shape,k))[:3] for k in KINDS]
        targets=sweep("targets",((*c,y,it,lr,SEEDS[0],"all")
                      for c in choose for y in LABELS
                      for it,lr in ((96,.02),(192,.01),(192,.04))))
        params=[config(best(targets,k)) for k in KINDS]
        rows=sweep("selected",((*p,s,"all") for p in params for s in SEEDS))
        for r in rows:
            path=OUT/f"models/{r['seed']}/{r['kind']}.txt"
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(RAW/"fit"/r["file"],path)
        for k in KINDS:
            vals=[r["objective"] for r in rows if r["kind"]==k]
            print(k,config(best(targets,k)),mean(vals),stdev(vals),flush=True)
        if ablate:
            sweep("inputs",((*p,s,m) for p in params if p[0] in ("self","self2","mlp")
                            for m in ABLATE if m!="no_order" or p[0]!="mlp" for s in SEEDS))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=16)
    parser.add_argument("--ablate",action="store_true")
    args=parser.parse_args()
    main(args.jobs,args.ablate)
