"""Where do changes in the wait at the ROB head come from?"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from bst_results import nodes
from compact_live import OUT, PRIOR, SEEDS, TREES, METHODS, read, online, setup
from retain_results import checked, load, recover

COUNTS = "loads misses gained lost net before after saved".split()


def one(name, old, new):
    ref=load("micro_"+name+"__o0")
    ident=np.column_stack((ref.pc.view("u8"), ref.va.view("u8")))
    a,_=nodes(name)
    pos=a["index"]
    assert np.all(np.diff(pos.astype(int))>0)
    depth=np.full(len(ident),-1,dtype=int)
    depth[pos]=a["depth"]
    assert np.array_equal(depth[pos],np.arange(len(pos))-a["first"].astype(int))
    out=[]
    for seed in SEEDS:
        base=recover(old[name,seed])
        t,p=checked(base,ref,ident)
        for model in METHODS:
            r=new[name,seed,model]
            cur=recover(r)
            u,q=checked(cur,ref,ident)
            before=ref.miss & (t==0)
            after=ref.miss & (u==0)
            counters=dict(loads=np.ones(len(ident),dtype=int),misses=ref.miss,
                          gained=after & ~before, lost=before & ~after,
                          net=after.astype(int)-before,before=p,after=q,
                          saved=p.astype(np.int64)-q)
            assert counters["saved"].sum()==float(r["legacy_pending_saved"])
            assert counters["net"].sum()==float(r["legacy_net"])
            group=np.where(~ref.miss,4,before.astype(int)*2+after)
            for code,tag in enumerate(["neither","gained","lost","both","other"]):
                mask=group==code
                if not mask.any(): continue
                totals={k:np.bincount(depth[mask]+1,weights=v[mask]) for k,v in counters.items()}
                for i in np.flatnonzero(totals["loads"]):
                    out.append(dict(name=name,seed=seed,kind=model,depth=i-1,status=tag,
                                    **{k:int(v[i]) for k,v in totals.items()}))
    print(name,len(out),"rows checked",flush=True)
    return out


def pool(raw, names, key, fields):
    result=defaultdict(lambda:defaultdict(int))
    for r in raw:
        if r["name"] not in names: continue
        row=result[r["kind"],*key(r)]
        for k in COUNTS:
            row[k]+=r[k]
    for (kind,*keys),row in sorted(result.items()):
        yield dict(kind=kind,**dict(zip(fields,keys)),**{k:row[k]/len(SEEDS) for k in COUNTS})


def main(jobs,mid):
    prefix='mid_' if mid else ''
    setup()
    old={(r["name"],int(r["seed"])):r for r in read(PRIOR/"transfer_live.csv")}
    new={(r["name"],int(r["seed"]),r["kind"]):r for r in read(OUT/("mid_live.csv" if mid else "tree_live.csv"))}
    with ThreadPoolExecutor(jobs) as workers:
        raw=[r for batch in workers.map(lambda n:one(n,old,new),TREES) for r in batch]
    for k in METHODS:
        for n in TREES:
            group=[r for r in raw if r["kind"]==k and r["name"]==n]
            for seed in SEEDS:
                batch=[r for r in group if r["seed"]==seed]
                run=new[n,seed,k]
                for a,b in (("loads","load_commits"),("saved","legacy_pending_saved"),("net","legacy_net"),
                            ("gained","legacy_gained"),("lost","legacy_lost")):
                    assert sum(r[a] for r in batch)==float(run[b])
    online.write(OUT/(prefix+"wait_depth.csv"),list(pool(raw,TREES[1:],lambda r:(r["depth"],),["depth"])))
    online.write(OUT/(prefix+"wait_outcome.csv"),list(pool(raw,TREES[1:],lambda r:(r["status"],),["status"])))
    def band(r):
        d=r["depth"]
        return "non_pivot" if d<0 else ("early" if d<21 else "deep")
    rows=[]
    for tag,group in [*((n,[n]) for n in TREES),("held_out",TREES[1:])]:
        for r in pool(raw,group,lambda r:(band(r),r["status"]),["band","status"]):
            rows.append(dict(group=tag,**r))
    online.write(OUT/(prefix+"wait.csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--mid",action="store_true")
    args=p.parse_args()
    main(args.jobs,args.mid)
