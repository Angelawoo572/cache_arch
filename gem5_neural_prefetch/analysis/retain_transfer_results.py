"""Matched index-level and pointer-layout evaluation. The model has no workload inputs."""
import os
from statistics import mean,stdev
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from retain_transfer import CASES,ARMS,simulate,setup,baseline
from retain_runs import OUT,SEEDS,read,online,one
from retain_results import recover,load,TRACES,checked,report


def roles(n,trace):
    # Infer the roles from the order of load PCs, then check each dependent
    # address against its producer's measured value. Nothing here runs online.
    if not n.startswith("index"):return []
    pc,va,value=trace[:,0],trace[:,1],trace[:,9]
    distinct=np.unique(pc)
    labels=["I","X"] if n=="index1" else ["I","J","X"]
    assert len(distinct)==len(labels)
    first=max(distinct,key=lambda p:np.sum(np.diff(va[pc==p])==4))
    start=int(np.flatnonzero(pc==first)[0])
    keys=pc[start:start+len(labels)]
    assert len(np.unique(keys))==len(keys)
    assert np.all(pc==keys[(np.arange(len(pc))-start)%len(keys)])
    group=[]
    for i,(name,key) in enumerate(zip(labels,keys)):
        pos=np.flatnonzero(pc==key)
        if i==0:
            assert np.all(np.diff(va[pos])==4)
        else:
            pos=pos[pos>0]
            scale=8 if name=="X" else 4
            assert len(np.unique(va[pos]-scale*value[pos-1]))==1
        group.append((name,key,pc==key))
    return group


def get(n,a,s):
    if n=="unseen_tree" and a=="b_only":
        r,=[x for x in read(OUT/"fresh.csv") if x["name"]==n and x["arm"]==a and int(x["seed"])==s]
        return recover(r)
    if n=="unseen_tree" and a in ("cross","gru"):
        # The first two kernels used the original build in the main experiment.
        original=os.environ["GEM5_BIN"]
        try:
            if os.getenv("RETAIN_ORIGINAL_BIN"):
                os.environ["GEM5_BIN"]=os.environ["RETAIN_ORIGINAL_BIN"]
            return one((n,a,s),True)
        finally:
            os.environ["GEM5_BIN"]=original
    return simulate((n,a,s),True)


def case(n):
    ref=load("micro_"+n+"__o0")
    ids=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    where=OUT/"inputs.csv" if n=="unseen_tree" else OUT/(n+"_input.csv")
    spec,=[r for r in read(where) if r["name"]==n]
    assert int(spec["same_values"]) and int(spec["loads"])==len(ids)
    trace=np.memmap(TRACES/n/"trace.bin","<u8","r").reshape(-1,10)
    groups=roles(n,trace)
    fast_row,=[r for r in read(TRACES/n/"baselines.csv") if r["arm"]=="fast"]
    if n=="unseen_tree":
        fast=recover(dict(fast_row,name=n))
    else:
        fast=baseline(n,"fast",0,True,True)
    fast.update(name=n,seed=0,train_input=0)
    ft,fp=checked(fast,ref,ids)
    rows=[]
    levels=[]
    for seed in SEEDS:
        base=get(n,"b_only",seed)
        bt,bp=checked(base,ref,ids)
        for a in ["fast",*ARMS]:
            if a=="fast" and seed!=SEEDS[0]:continue
            if a=="fast":r,t,p=fast,ft,fp
            elif a=="b_only":r,t,p=base,bt,bp
            else:
                r=get(n,a,seed)
                t,p=checked(r,ref,ids)
            result=report(r,base if a!="fast" else fast,t,bt if a!="fast" else ft,
                          ref.miss,p,bp if a!="fast" else fp)
            if a=="fast":
                for k in ("ipc_vs_b_pct","dram_vs_b_pct","net","gained","lost","cycles_saved","pending_saved"):
                    result[k]=""
            result["ipc_vs_fast_pct"]=100*(fast["cycles"]/r["cycles"]-1)
            result["ipc_vs_nopf_pct"]=100*(float(spec["nopf_cycles"])/r["cycles"]-1)
            result["dram_vs_fast_pct"]=100*(r["dram_bytes_per_ki"]/fast["dram_bytes_per_ki"]-1)
            result["net_vs_fast"]=int((ref.miss & (t==0)).sum())-int((ref.miss & (ft==0)).sum())
            for k in ("relay_queries","relay_proposals","relay_grants","memo_hits","path_considered","macs"):
                result["learned_"+k]=r.get("learned_"+k,0)
            rows.append(result)
            for label,pc,mask in groups:
                misses=mask & ref.miss
                levels.append(dict(name=n,arm=a,seed=0 if a=="fast" else seed,level=label,pc=hex(int(pc)),
                    loads=int(mask.sum()),original_misses=int(misses.sum()),timely=int((misses&(t==0)).sum()),
                    late=int((misses&(t==1)).sum()),pending=int(p[mask].sum()),
                    fast_pending=int(fp[mask].sum())))
    print(n,len(rows),"checked",flush=True)
    return rows,levels


def aggregate(rows,keys,metrics):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for group,g in groups.items():
        d=dict(zip(keys,group))
        assert len(g)==len({r["seed"] for r in g})==(1 if d["arm"]=="fast" else len(SEEDS))
        d["runs"]=len(g)
        for k in metrics:
            v=[float(r[k]) for r in g if r[k]!=""]
            d[k]=mean(v) if v else ""
            if k in ("ipc_vs_b_pct","ipc_vs_fast_pct","net","net_vs_fast"):
                d[k+"_sd"]=stdev(v) if len(v)>1 else ""
        yield d


if __name__=="__main__":
    setup()
    # The tree uses the original image for two existing runs. Switch it only
    # after all new-input workers finish.
    with ThreadPoolExecutor(4) as pool:
        tests=list(pool.map(case,CASES))
    tests.append(case("unseen_tree"))
    full=[r for rs,_ in tests for r in rs]
    pcs=[r for _,ps in tests for r in ps]
    online.write(OUT/"transfer_live.csv",full)
    online.write(OUT/"transfer_pc.csv",pcs)
    online.write(OUT/"transfer_levels.csv",list(aggregate(pcs,["name","arm","level","pc"],
                 ["loads","original_misses","timely","late","pending","fast_pending"])))
    fields=("cycles ipc ipc_vs_nopf_pct ipc_vs_fast_pct ipc_vs_b_pct accuracy timeliness "
            "coverage gained lost net net_vs_fast dram_vs_fast_pct dram_vs_b_pct macs_per_load "
            "learned_jump_hits learned_jump_grants learned_jump_proposed learned_path_considered "
            "learned_relay_queries learned_relay_proposals learned_local_sent learned_use_local "
            "learned_roots_sent learned_children_sent learned_macs rob_pending controller_avg_read_queue "
            "issue_full xlat_misses xlat_hits l2_mshr_blocked_cycles_per_ki l3_mshr_blocked_cycles_per_ki").split()
    online.write(OUT/"transfer_effects.csv",list(aggregate(full,["name","arm"],fields)))
