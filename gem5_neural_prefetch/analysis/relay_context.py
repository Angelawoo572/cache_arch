"""Does an observed query key expose an earlier useful tree path?

This is an offline diagnostic for the supplied search kernel. It validates
the role reconstruction against actual branch destinations. No PC, key or
trace label captured here is used by the live predictor.
"""
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from relay_inputs import RAW, OUT, TRACES
from relay_trials import TEST, TRAIN
from relay_confirm import NAME
from online_runs import write
from group_trials import read
from link_opportunity import links,history
from np_streams import Capture,EV_FILL,cache_fields
from temporal_trials import ROOT
from trace_io import read_trace

TREES=["branch_train","tree","branch_test",NAME]


def lead(name,x,src,dst,group):
    """Optimistic issue lead at the first observed L2 or LLC fill of the source."""
    f,=[r for r in read(TRACES/name/"baselines.csv") if r["arm"]=="fast"]
    period=int(f["period"])
    pa=read_trace(ROOT/f["run"]/"m5out/demands.bin","<u8").reshape(-1,2)[:,1]>>6
    events=Capture(TRACES/"capture"/name).stream("cache").read()
    code=cache_fields(events[:,1])
    keep=(code["event"]==EV_FILL)&(code["level"]>=2)&~code["inst"]
    t=events[keep,0]
    line=events[keep,2]
    level=code["level"][keep]
    # Lexicographic (physical line, tick) match starting at the L1 miss.
    order=np.lexsort((t,line))
    def pairs(a,b):
        return np.rec.fromarrays([a,b],names="pa,tick")
    keys=pairs(line[order],t[order])
    loc=np.searchsorted(keys,pairs(pa[src],x[src,2]*period))
    idx=order[np.minimum(loc,len(order)-1)]
    ok=(loc<len(order))&(pa[src]==line[idx])&(t[idx]<(x[src,4]+1)*period)
    ok&=(x[dst,5]>0)&(x[dst,6]>0)
    out=[]
    for l in (0,2,3):
        take=ok if not l else ok&(level[idx]==l)
        if not take.any():continue
        gap=x[dst[take],5].astype("i8")-((t[idx[take]]+period-1)//period).astype("i8")
        cost=x[dst[take],6].astype("i8")
        row=dict(name=name,group=group,level=l,targets=len(src),measured=int(take.sum()),
                 p10=np.percentile(gap,10),p50=np.median(gap),p90=np.percentile(gap,90),
                 service_p50=np.median(cost))
        # Counterfactual only. A perfect address available at source miss
        # ignores whether temporal memory actually contains that address.
        early=x[dst[take],5].astype("i8")-x[src[take],2].astype("i8")
        row.update(early_p50=np.median(early),early_fits_0=int(np.sum(early>=cost)),
                   early_fits_21=int(np.sum(early>=cost+21)),early_fits_51=int(np.sum(early>=cost+51)))
        for d in (0,2,4,8,16,32):
            row["starts_"+str(d)]=int(np.sum(gap>d))
            row["fits_"+str(d)]=int(np.sum(gap>=cost+d))
        out.append(row)
    return out


def horizons(name):
    x=np.memmap(TRACES/name/"trace.bin",dtype="<u8",mode="r").reshape(-1,10)
    v=x[:,1]
    s=np.flatnonzero(np.r_[True,(v[1:]>>6)!=(v[:-1]>>6)])
    linked=links(v,x[:,9],s[:-1],s[1:])>=0
    prev,*_=history(x[:,0],v,s[:-1],s[1:],linked)
    probe=np.fromfile(RAW/(name+".hops"),"<u8").reshape(-1,3)
    bounded={(int(i),int(h)):int(line) for i,h,line in probe}
    broken=np.r_[0,np.cumsum(~linked)]
    results=[]
    for h in range(1,9):
        a,b=s[:-h],s[h:]
        valid=(broken[h:]==broken[:-h]) & (x[a,3]==1) & (x[b,7]==1)
        valid&=(x[a,2]>0)&(x[b,5]>0)&(x[b,6]>0)
        lead=x[b[valid],5].astype("i8")-x[a[valid],2].astype("i8")
        cost=x[b[valid],6].astype("i8")
        r=dict(name=name,hops=h,targets=len(lead),p50=np.median(lead))
        pos=np.flatnonzero(valid)
        recent=prev[pos]
        prior=np.maximum(recent,0)
        visible=(recent>=0)&(broken[prior+h]==broken[prior])&(x[s[prior+h],4]+3<x[a[pos],2])
        correct=visible & ((v[s[prior+h]]>>6)==(v[b[pos]]>>6))
        r.update(visible=int(visible.sum()),same=int(correct.sum()))
        filtered=probe[probe[:,1]==h]
        # A row can only offer a particular hop once per lookup.
        which=np.isin(a[pos],filtered[:,0])
        bmatch=np.zeros(len(pos),bool)
        for i in np.flatnonzero(which):
            p=pos[i]
            bmatch[i]=bounded[int(a[p]),h]==v[b[p]]>>6
        r.update(bounded_offers=len(filtered),bounded_linked=int(which.sum()),
                 bounded_correct=int(bmatch.sum()))
        for d in (0,21,51):
            r["fits_"+str(d)]=int(np.sum(lead>=cost+d))
            r["same_fits_"+str(d)]=int(np.sum(correct & (lead>=cost+d)))
            r["bounded_fits_"+str(d)]=int(np.sum(bmatch & (lead>=cost+d)))
        results.append(r)
    return results


def ordinary(name):
    x=np.memmap(TRACES/name/"trace.bin",dtype="<u8",mode="r").reshape(-1,10)
    v=x[:,1]
    s=np.flatnonzero(np.r_[True,(v[1:]>>6)!=(v[:-1]>>6)])
    src,dst=s[:-1],s[1:]
    ok=(links(v,x[:,9],src,dst)>=0)&(x[src,3]==1)&(x[dst,7]==1)
    return lead(name,x,src[ok],dst[ok],"linked")


def tree(name):
    x=np.memmap(TRACES/name/"trace.bin",dtype="<u8",mode="r").reshape(-1,10)
    pc,v,t,miss,commit,issue,svc,residual,pending,val=x.T
    # The three reads at node offset zero are the optional query load, root,
    # and subsequent node keys. Their distinct occurrence counts identify them.
    cnt=Counter(pc[v%64==0].tolist())
    query,root,node=sorted(cnt,key=cnt.get)
    assert cnt[query]<cnt[root]<cnt[node] and abs(2*cnt[query]-cnt[root])<=1
    s=np.flatnonzero(pc==root)
    keyed=s[s>0]
    keyed=keyed[pc[keyed-1]==query]
    # The binary reads both child words with a conditional move. Compare
    # unsigned keys. Verify that the selected word names the next node.
    src=np.flatnonzero((pc[:-3]==node)|(pc[:-3]==root))
    src=src[(pc[src+3]==node) & (v[src+1]//64==v[src]//64) & (v[src+2]//64==v[src]//64)]
    pos=np.searchsorted(s,src,side="right")-1
    use=(pos>=0)&np.isin(s[np.maximum(pos,0)],keyed)
    src=src[use]
    q=s[pos[use]]-1
    assert np.all(v[src+1]==v[src]+8) and np.all(v[src+2]==v[src]+16)
    step=1+(val[q]>val[src]).astype(int)
    assert np.all(val[q]!=val[src])
    assert np.all(val[src+step]==v[src+3])
    target=src+3
    dest=residual[target].astype(bool)
    active=dest & (miss[src]>0) & (t[src]>0)
    known=active & (commit[q]<t[src])
    other=src+3-step
    summary=dict(name=name,queries=len(s),query_loads=len(keyed),residual=int(residual.sum()),
                 matched_comparisons=len(src),linked_residual=int(dest.sum()),
                 source_miss=int(active.sum()),query_retired=int(known.sum()),
                 distinct_nonnull_other=int((known & (val[other]!=0) & (val[other]!=v[target])).sum()),
                 query_pc=hex(query),root_pc=hex(root),node_pc=hex(node))
    # A comparison can resolve a field only after the actual node word is
    # available. A match in all retained bits means "unknown", not equality.
    # Learn the field direction from past retired edges. Kernel-specific
    # load roles here are observational, not predictions made by the CPU.
    comparisons=[]
    qkey=val[q]
    nodekey=val[src]
    past=np.searchsorted(commit[target]+3,t[src],side="left")
    for bits in (4,8,12,16,20,24,32,64):
        a=qkey>>(64-bits)
        b=nodekey>>(64-bits)
        resolved=known & (a!=b)
        correct=wrong=0
        for direction in (a<b,a>b):
            ids=np.flatnonzero(direction)
            # Latest previously retired transition in the same direction.
            eligible=np.flatnonzero(known & direction)
            ix=np.searchsorted(ids,past[eligible],side="left")
            actual=step[eligible[ix>0]]
            pred=step[ids[ix[ix>0]-1]]
            correct+=int(np.sum(actual==pred))
            wrong+=int(np.sum(actual!=pred))
        comparisons.append(dict(name=name,bits=bits,source_misses=int(active.sum()),
                                key_visible=int(known.sum()),unequal=int(resolved.sum()),
                                correct=correct,wrong=wrong,abstain=int(known.sum())-correct-wrong))
    # Keep complete known-key searches only. At key retirement, offer up to
    # four previously observed miss lines from the same high-bit prefix.
    # Fitting a table never uses the residual flag or upcoming query.
    paths=[]
    for j in keyed:
        k=np.searchsorted(s,j)+1
        if k==len(s):continue
        end=s[k]
        if pc[end-1]==query:end-=1
        nodes=np.arange(j,end)
        nodes=nodes[(pc[nodes]==node)|(pc[nodes]==root)]
        ids=nodes[miss[nodes]==1]
        paths.append((int(val[j-1]),int(commit[j-1]),int(commit[end-1]),ids))
    total=sum(int(residual[ids].sum()) for _,_,_,ids in paths)
    rows=[]
    for bits in (0,4,6,8,10,12,16):
        for order in ("first","last"):
            table={}
            sent=found=reach=0
            for key,now,end,ids in paths:
                tag=key>>(64-bits)
                index=(tag^(tag>>8))&255
                before=table.get(index)
                if before and before[0]==tag and before[1]+3<now:
                    addr=before[2]
                    sent+=len(addr)
                    for i in ids:
                        if residual[i] and int(v[i]>>6) in addr:
                            found+=1
                            reach+=int(int(issue[i])>=now+int(svc[i]))
                table[index]=(tag,end,{int(v[i]>>6) for i in (ids[:4] if order=="first" else ids[-4:])})
            rows.append(dict(name=name,bits=bits,order=order,complete_searches=len(paths),
                             residual=total,offered=sent,matched=found,lead_fits=reach))
    return summary,rows,comparisons,lead(name,x,src[known],target[known],"known_key")


def memo(name):
    args=[RAW/"reuse",TRACES/name/"trace.bin",OUT/"models/811/compact.txt",name,
          OUT.parent/"paths/models/811/path_time.txt",RAW/(name+".hops")]
    return subprocess.check_output(args,text=True).splitlines()


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        field=list(pool.map(memo,[*TRAIN,*TEST,NAME]))
        trees=list(pool.map(tree,TREES))
        other=["walk_train","walk_test","list","bucket_test","hash"]
        extra=list(pool.map(ordinary,other))
        span=list(pool.map(horizons,[*TREES,*other]))
    cols="name entries loads queries fields hits reused_fields write_drops macs field_macs_per_load".split()
    write(OUT/"score_reuse.csv",[dict(zip(cols,row)) for lines in field for row in csv.reader(lines)])
    write(OUT/"horizons.csv",[r for group in span for r in group])
    write(OUT/"return_lead.csv",[r for group in [*(t[3] for t in trees),*extra] for r in group])
    write(OUT/"comparison_inputs.csv",[s for s,_,_,_ in trees])
    write(OUT/"key_paths.csv",[r for _,rows,_,_ in trees for r in rows])
    write(OUT/"key_compare.csv",[r for _,_,rows,_ in trees for r in rows])
