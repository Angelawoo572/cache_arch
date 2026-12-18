"""Report frozen ranking policies on separate trace inputs and the packed storage bill."""
from concurrent.futures import ThreadPoolExecutor
from statistics import mean,stdev
import argparse
import numpy as np

from retain_integer import (OUT,online,read,read_config,gate_model,MODULES,reload,delay,
                            score,gate_input,installed,tokens)
from retain_fit import SEEDS, INVALID, probe, config, TRACES, target, HORIZON, storage
from retain_runs import EVAL
from retain_memory import DELAYS


def ledger(models):
    cfg=read_config()
    policy,=[r for r in read(OUT/"retention.csv") if int(r["chosen"])]
    gate,dim,gc=gate_model(SEEDS[0])
    rows=[]
    for r in models:
        if int(r["seed"])!=SEEDS[0]: continue
        k=r["kind"]
        # Two ordered eight-nibble fields, two bits each for count and mask.
        memo=(2*(64+2+2)+32+7)//8
        state=storage(cfg)["state_bytes"]
        gate_bytes=(dim+3)*len(gate[1])+4
        table=int(policy["extra_bytes"])
        field=683   # See relay/methods.md
        shared=33000  # See producer/footprint_dual.csv
        image=int(r["image_bytes"])
        scratch=int(r["state_bytes"])
        total=state+field+memo+table+gate_bytes+image+scratch
        row=dict(kind=k,hidden=r["h"],gate_parameters=(dim+2)*len(gate[1]),gate_bytes=gate_bytes,
                 rank_parameters=r["parameters"],rank_image_bytes=image,rank_scratch_bytes=scratch,
                 path_bytes=state,retention_bytes=table,field_bytes=field,memo_bytes=memo,
                 a_bytes=total,shared_and_b_bytes=shared,bytes_above_fast=total+shared,
                 gate_macs=(dim+1)*len(gate[1]),gate_cycles=gc)
        for t in range(1,cfg["length"]+1):
            c=MODULES[k].cost(k,int(r["h"]),t)
            row.update({f"rank_macs_{t}":c["macs"],f"rank_cycles_{t}":c["cycles"],
                        f"handoff_{t}":2+(t+3)//4+gc+c["cycles"]+5})
        assert row[f"handoff_{cfg['length']}"]==int(r["full_delay"])
        rows.append(row)
    online.write(OUT/"cost.csv",rows)


def trace(n,models):
    a=probe(n,config())
    end=np.memmap(TRACES/n/"trace.bin","<u8","r").reshape(-1,10)[-1,4]
    x=a[a[:,0,1]+HORIZON < end]
    u=tokens(x)
    ids=x[:,:,2]
    valid=ids!=INVALID
    cap=len(np.unique(ids[target(x,DELAYS[0])]))
    out=[]
    for r in models:
        s=int(r["seed"])
        g,d,gc=gate_model(s)
        kind=r["kind"]
        m=reload(r)
        z=MODULES[kind].scores(m,u) if len(x) else np.empty(valid.shape)
        pos=np.argsort(np.argsort(-np.where(valid,z,-np.inf),axis=1,kind="stable"),axis=1)
        admit=score(g,gate_input(x,d))>=int(r["gate_cut"])
        use=admit[:,None] & valid & (z>=float(r["rank_cut"])) & (pos<int(r["degree"]))
        when=delay(m,gc,x)
        step=int(installed(s,"b_only").read_text().split()[11])
        hit=target(x,when[:,None]+pos*step)
        miss=target(x,when[:,None]+pos*step+DELAYS[1]-DELAYS[0])
        def reach(mask):
            return len(np.unique(ids[use & mask]))
        row=dict(name=n,kind=kind,seed=s,hits=len(x),grants=int(admit.sum()),cap21=cap,
                 proposals=int(use.sum()),correct=int((use&(ids!=0)).sum()),hit_unique=reach(hit),
                 miss_unique=reach(miss),first=reach(hit&(pos==0)),at_common=reach(target(x,DELAYS[0]+pos*step)))
        for i in range(x.shape[1]):
            row[f"used_{i+2}"]=int(use[:,i].sum())
            row[f"timely_{i+2}"]=len(np.unique(ids[:,i][use[:,i] & hit[:,i]]))
        out.append(row)
    print(n,len(x),cap,flush=True)
    return out


def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["name"],r["kind"]),[]).append(r)
    for (n,k),group in groups.items():
        d=dict(name=n,kind=k)
        assert len(group)==len(SEEDS)
        for j in group[0]:
            if j in ("name","kind","seed"):continue
            d[j]=mean(r[j] for r in group)
        d["sd_hit"]=stdev(r["hit_unique"] for r in group)
        yield d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    models=read(OUT/"integer.csv")
    ledger(models)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows=[r for g in pool.map(lambda n:trace(n,models),EVAL) for r in g]
    online.write(OUT/"replay.csv",rows)
    online.write(OUT/"reach.csv",list(summary(rows)))
