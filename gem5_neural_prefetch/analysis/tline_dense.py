"""Development diagnostic. Hold the query, candidate set and learning tasks fixed."""
import itertools
import math
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tline_data import TRACE, RAW, OUT, TRAIN, HORIZON, samples, read, write
from tline_fit import SEEDS, target, valid
from tline_net import Net, cost


def logbin(x):
    return np.minimum(15,np.frexp(x.astype(float))[1]).astype("u1")


def dense(name,split,a):
    # Collapse only adjacent loads of one line. Build each token at the first
    # retirement on a different line. Later fields cannot change that token.
    data=np.memmap(TRACE/name/"trace.bin",dtype="<u8",mode="r").reshape(-1,10)
    commits=data[:,4]
    assert np.all(commits[1:]>=commits[:-1])
    boundary=commits[len(data)*3//4]
    lo,hi=(boundary,commits[-1]) if split else (0,boundary)
    data=data[np.searchsorted(commits,lo):np.searchsorted(commits,hi-HORIZON)]
    lines=data[:,1]>>6
    first=np.flatnonzero(np.r_[True,lines[:-1]!=lines[1:]])
    line=lines[first].astype("i8")
    pc=data[first,0]&65535
    sig=(pc^(pc>>4)^(pc>>8)^(pc>>12))&15
    service=logbin(data[first,6])
    times=data[first,4]
    gap=logbin(np.diff(times))
    delta=np.diff(line)
    linked=np.zeros(len(delta),dtype=bool)
    for j in range(3):
        prev=first[:-1]+j
        ok=prev<first[1:]
        value=data[prev[ok],9]
        linked[ok]|=(value!=0)&((value>>6)==line[1:][ok])
    f=np.zeros((len(first),16),dtype="u1")
    f[:,0]=sig
    f[1:,1]=sig[:-1]
    f[1:,2]=15*(pc[1:]==pc[:-1])
    f[2:,3]=15*(pc[2:]==pc[:-2])
    f[1:,4]=logbin(abs(delta))
    f[1:,5]=15*(delta<0)
    f[1:,6]=15*((line[:-1]>>6)==(line[1:]>>6))
    f[1:,7]=15*linked
    f[1:,8]=service[:-1]
    f[:,9]=service
    f[1:,10]=gap
    f[2:,11]=gap[:-1]
    f[2:,12]=logbin(abs(delta[:-1]))
    f[2:,13]=15*(delta[:-1]<0)
    f[2:,14]=15*linked[:-1]
    f[2:,15]=15*(delta[1:]==delta[:-1])

    # Strict inequality prevents same-cycle sampling of retirement data.
    end=np.searchsorted(times,a["time"],side="left")
    assert np.all(end>0)
    assert np.array_equal(f[end-1,0],a["x"][:,1])
    assert np.array_equal(f[end-1,9],a["x"][:,8])
    assert np.array_equal(logbin(a["time"]-times[end-1]),a["x"][:,10])
    print(name,split,len(a),"hits",len(first),"visits",int(hi)-int(lo)-HORIZON,
          "cycles",int(end.min()),"minimum prefix",flush=True)
    return f,end


def windows(features,end,current):
    # Every window ends with exactly the original association hit.
    idx=end[:,None]-np.arange(15,0,-1)
    events=np.zeros((len(current),16,16),dtype="u1")
    events[:,:15]=features[np.maximum(idx,0)]
    events[:,:15][idx<0]=0
    events[:,15]=current
    return events,np.minimum(end+1,16).astype("u1")


def dataset(split):
    result=[]
    for name in TRAIN:
        a=samples(name,split)
        x=a["x"]
        result.append((a,dict(sparse=windows(x,np.arange(len(a)),x),
                              dense=windows(*dense(name,split,a),x))))
    return result


def infer(model,ledger,events,n,c,t):
    packed=np.column_stack([np.minimum(n,t),events[:,-t:].reshape(-1,t*16),c.reshape(-1,32)])
    proc=subprocess.run([RAW/"dense",model],input=packed.tobytes(),capture_output=True,check=True)
    assert list(map(int,proc.stderr.split()))==[ledger["macs"],ledger["cycles"]]
    return np.frombuffer(proc.stdout,dtype="<i4").reshape(-1,4)


def last_logits(net,x,c):
    # Exactly the final query of Net.forward, without all the prefix readouts.
    v=torch.tanh(net.encoder(x))
    q=torch.tanh(net.query(v[:,-1:]))
    k=torch.tanh(net.key(v))
    logits=(q*k).sum(-1)*(2/math.sqrt(net.width))+net.relative.flip(-1)
    context=(logits.softmax(-1)[:,None]@v)
    u=v[:,-1:]+net.option(c)+net.project(context)
    return net.output(torch.tanh(u)).squeeze(-1)


def train(net,trainset,source,shuffle,seed,ledger,recipe):
    # Use the same 32-hit segments and final 16 training positions as tline_fit.
    # The 16-position prefix means all the sparse windows are complete.
    steps=int(recipe["steps"])
    rng=np.random.default_rng(seed)
    perm=np.random.default_rng(seed)
    t=net.history
    batches=[]
    for a,hist in trainset:
        y,wt=target(a,ledger["cycles"],recipe["label"])
        events,n=hist[source]
        assert np.all(n[16:]>=t)
        batches.append((events[:,-t:],a["c"],y,wt*valid(a)))
    arrays=[torch.from_numpy(np.concatenate(z)).float() for z in zip(*batches)]
    x,c,y,w=arrays
    x/=15
    c/=15
    p=(y*w).sum()/w.sum()
    loss=torch.nn.BCEWithLogitsLoss(pos_weight=(1-p)/p,reduction="none")
    opt=torch.optim.Adam(net.parameters(),lr=float(recipe["rate"]))
    for step in range(steps):
        offset=0
        indices=[]
        for batch in batches:
            base=rng.integers(0,len(batch[0])-32+1,(6,1))
            indices.append(offset+base+np.arange(16,32))
            offset+=len(batch[0])
        idx=np.concatenate(indices).ravel()
        seq=x[idx]
        if shuffle:
            # Exchange whole historical tokens. Current event stays last.
            order=perm.permuted(np.broadcast_to(np.arange(t-1),(len(idx),t-1)),axis=1)
            seq[:,:-1]=seq[np.arange(len(idx))[:,None],order]
        out=last_logits(net,seq,c[idx])
        if step==0:
            with torch.no_grad():
                rows=c[idx,None].expand(-1,t,-1,-1)
                full=net(seq,rows,None)[:,-1]
                torch.testing.assert_close(full,out,atol=1e-6,rtol=0)
        err=(loss(out,y[idx])*w[idx]).sum()/w[idx].sum().clamp_min(1)
        opt.zero_grad()
        err.backward()
        opt.step()


def credit(val,logits,cycles,fixed=None):
    # Same tie-breaking, credit and calibration as tline_fit.validate. The
    # additional ceiling gives every possible target first issue priority.
    parts=[]
    reference=ceiling=0
    for j,(a,_) in enumerate(val):
        score=logits[j].astype(np.int64)
        score[~valid(a)]=-2**40
        rank=np.argsort(np.argsort(-score,kind="stable"),kind="stable")
        k,t,s,r,m,_=a["y"].transpose(2,0,1)
        key=k.astype(np.int64)+(j<<40)
        ok=(m>0)&(s>0)&(r>0)
        reference+=len(np.unique(key[ok&(t>=s+21)]))
        ceiling+=len(np.unique(key[ok&(t>=s+4+cycles)]))
        hit=ok&(t>=s+4+cycles+rank)
        parts.append(np.stack([score,rank,key,hit],-1).reshape(-1,4))
    score,rank,key,hit=np.concatenate(parts).T
    ranked=len(np.unique(key[hit!=0]))
    if fixed is not None:
        grant=(score>=fixed["cut"])&(rank<fixed["degree"])
        unique=len(np.unique(key[grant&(hit!=0)]))
        return dict(unique=unique,objective=2*unique/(grant.sum()+reference))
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
        f1=2*gains/(np.arange(1,len(gains)+1)+reference)
        i=int(np.argmax(f1*stops))
        items.append(dict(degree=degree,cut=int(score[order[i]]),objective=f1[i],
                          unique=int(gains[i]),grants=i+1,reference=reference,
                          ceiling=ceiling,ranked=ranked))
    return max(items,key=lambda a:(a["objective"],-a["grants"],-a["degree"]))


def predict(model,ledger,val,source,t):
    return [infer(model,ledger,*hist[source],a["c"],t) for a,hist in val]


def check(val):
    recipes=[r for r in read(OUT/"selected.csv") if r["kind"]=="self"]
    assert {int(r["seed"]) for r in recipes}==set(SEEDS)
    for r in recipes:
        h,t=int(r["width"]),int(r["history"])
        ledger=cost("self",h,t)
        model=OUT/f"models/{r['seed']}/self.txt"
        pred=predict(model,ledger,val,"sparse",t)
        result=credit(val,pred,ledger["cycles"])
        for k in ("degree","cut","unique","grants","reference","objective"):
            assert abs(float(r[k])-result[k])<1e-12
        assert r["label"]=="timely" and r["inputs"]=="all"
    return recipes[0]


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    val=dataset(1)
    trainset=dataset(0)
    recipe=check(val)
    rows=[]
    with TemporaryDirectory(dir=RAW) as tmp:
        model=tmp+"/net.txt"
        for h,t in itertools.product((2,4),(4,8,16)):
            ledger=cost("self",h,t)
            # Historical key/value work only. Each projection and tanh stage
            # completes before the next. Current callback is already charged.
            projection=16*h+h*h
            delay=math.ceil(16*h/32)+math.ceil(h*h/32)+2*math.ceil(h/8)
            for seed in SEEDS:
                for source,shuffle in itertools.product(("sparse","dense"),(False,True)):
                    torch.manual_seed(seed)
                    net=Net("self",h,t)
                    train(net,trainset,source,shuffle,seed,ledger,recipe)
                    net.export(model)
                    pred=predict(model,ledger,val,source,t)
                    projected=t-1 if source=="dense" else 0
                    equal=credit(val,pred,ledger["cycles"])
                    late=ledger["cycles"]+projected*delay
                    charged=credit(val,pred,late)
                    fixed=credit(val,pred,late,equal)
                    row=dict(width=h,history=t,seed=seed,source=source,
                             training="permuted" if shuffle else "ordered",
                             cycles=ledger["cycles"],macs=ledger["macs"],
                             projection_cycles=projected*delay,projection_macs=projected*projection,
                             **equal,charged_cycles=late,charged_fixed_unique=fixed["unique"],
                             charged_fixed_objective=fixed["objective"])
                    row.update({"charged_"+k:v for k,v in charged.items() if k!="reference"})
                    rows.append(row)
            print(h,t,"done",flush=True)
    write(OUT/"dense.csv",rows)


if __name__=="__main__":
    main()
