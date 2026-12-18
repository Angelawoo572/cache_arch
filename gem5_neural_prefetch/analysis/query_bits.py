"""Choose a small direct index using feature repetition on early inputs.

No field accuracy, address identities or test cases enter bit selection. All
tags retain every token and the actual count for a collision-safe equality.
"""
import numpy as np
import sys
from query_runs import online, OUT, RAW, SEEDS, TRAIN, one, publish, read, setup
from query_reuse import SIZES
from qfield import read_data
from statistics import geometric_mean


def learn():
    _,_,_,train=read_data(RAW/"train.csv")
    group,_,_,valid=read_data(RAW/"validation.csv")
    tr,tn=np.unique(train.reshape(len(train),56),axis=0,return_counts=True)
    X=((tr[:,:,None]>>np.arange(4))&1).reshape(len(tr),-1)
    # Minimize collisions between weighted snapshots, one wire per step.
    index=np.zeros(len(tr),int)
    chosen=[]
    for b in range(7):
        def objective(bit):
            cell=index+(X[:,bit]<<b)
            p=np.bincount(cell,weights=tn/tn.sum())
            return p@p
        bit=min((i for i in range(X.shape[1]) if i not in chosen),key=objective)
        index+=X[:,bit]<<b
        chosen.append(bit)
    rows=[]
    for g in np.unique(group):
        v=valid[group==g].reshape(-1,56)
        _,idx,order=np.unique(v,axis=0,return_index=True,return_inverse=True)
        order=order.reshape(-1)
        # Preserve the pilot comparison to the original XOR projection.
        first=v[idx].astype(int)
        xor=np.full(len(idx),np.sum(first[0].reshape(4,14)[:,0]>0),int)
        for j in range(56):
            shift=j%7
            xor^=(first[:,j]<<shift)^(first[:,j]>>(7-shift))
        idxbits=sum(((first[:,bit//4]>>(bit%4))&1)<<b for b,bit in enumerate(chosen))
        for size in SIZES:
            for method,value in (("xor",xor),("selected",idxbits)):
                mapped=value&(size-1)
                slots=[-1]*size
                hits=0
                for item in order:
                    k=mapped[item]
                    hits+=slots[k]==item
                    slots[k]=item
                rows.append(dict(group=g,method=method,rows=size,accesses=len(order),
                                 distinct=len(idx),indices=len(set(mapped)),hits=hits,rate=hits/len(order),
                                 index_bits=" ".join(map(str,chosen)) if method=="selected" else ""))
    online.write(OUT/"index.csv",rows)
    print("Selected bit positions",chosen)
    return chosen


def plan(arm,kind,size,seeds,which):
    for seed in seeds:
        where=OUT/"plans"/str(seed)
        cfg=(where/("q_"+kind+".txt")).read_text().strip()
        publish(where/(arm+".txt"),cfg.replace("queryA ","queryBitReuse ",1)+
                f" {size} "+" ".join(map(str,which))+"\n")


def choose():
    data=[]
    indices=next(r["index_bits"] for r in read(OUT/"index.csv") if r["method"]=="selected")
    for size in SIZES:
        arm="bits_"+str(size)
        rows=[one((n,arm,SEEDS[0]),True) for n in TRAIN]
        base=[one((n,"old",SEEDS[0]),True) for n in TRAIN]
        ratios=[b["cycles"]/r["cycles"] for b,r in zip(base,rows)]
        data.append(dict(arm=arm,size=size,bytes=37*size+7,**dict(zip(TRAIN,ratios)),
            ipc_ratio=geometric_mean(ratios),hits=sum(r.get("learned_query_reused",0) for r in rows),
            computed=sum(r.get("learned_query_scored",0) for r in rows),
            macs=sum(r.get("learned_query_field_macs",0) for r in rows)))
    best=max(data,key=lambda r:(r["ipc_ratio"],-r["bytes"]))
    for row in data:row["chosen"]=int(row is best)
    online.write(OUT/"bits_screen.csv",data)
    print("Selected",best)
    for k in ("cross","mlp"):plan("reuse_"+k,k,best["size"],SEEDS,indices.split())


if __name__=="__main__":
    setup()
    if sys.argv[1]=="prepare":
        which=learn()
        for size in SIZES:plan("bits_"+str(size),"cross",size,SEEDS[:1],which)
    elif sys.argv[1]=="labels":print(*["bits_"+str(k) for k in SIZES])
    elif sys.argv[1]=="select":choose()
