"""Can a lookup at the key recover a deeper node? Diagnostic on two static tries.

The decoder is given the representation of this four-way trie, including the
stream of query keys. Each depth is a separate run with the whole table.
All complete queries may probe even if they will not reach the chosen depth.
Only previously committed, verified key-prefix to line pairs can be returned.
"""
from math import ceil
import numpy as np

from retain_forks import OUT, TRACES, decode, links, write


def extract(n):
    x=np.memmap(TRACES/n/"trace.bin","<u8","r").reshape(-1,10)
    line=x[:,1]>>6
    starts=np.flatnonzero(np.r_[True,line[1:]!=line[:-1]])
    word=links(line,x[:,9]>>6,starts[:-1],starts[1:])
    edge=np.flatnonzero(word>=0)
    child=starts[1:][edge]
    _,_,depth,key,valid,ok=decode(x,edge,starts[edge],word[edge],child)
    assert np.all(valid==ok)
    q=np.unique(key[valid])
    # Skip partial queries at the two boundaries. Identify the key stream
    # separately from the per-depth hits. Do not condition probes on a miss.
    q=q[1:-1]
    assert np.all(np.diff(x[q,1])==8)
    assert np.all(x[q,5]>0) and np.all(x[q,6]>0)
    reach=np.full((1+int(depth[valid].max()),len(q)),-1,dtype=int)
    sel=valid & (key>=q[0]) & (key<=q[-1])
    reach[depth[sel],np.searchsorted(q,key[sel])]=child[sel]
    return x,q,reach


def sweep(n):
    x,q,reach=extract(n)
    for d,dst in enumerate(reach,1):
        # Shifting a key only needs the depth specific to this experiment.
        prefix=x[q,9]>>(64-2*d)
        real=dst>=0
        positions=np.flatnonzero(real)
        # Publish a mapping five cycles after seeing the destination retire.
        ready=x[dst[real],4]+5
        lines=x[dst,1]>>6
        residual=real & (x[dst,7]==1)
        for trigger,ts in (("key_return",x[q,5]+x[q,6]),("key_commit",x[q,4])):
            order=np.argsort(ts,kind="stable")
            cutoff=np.searchsorted(ready,ts,side="left")
            lead=x[dst,5].astype(np.int64)-x[dst,6].astype(np.int64)-ts.astype(np.int64)
            for size in (64,128,256):
                slot=(prefix & (size-1)).astype(int)
                table=[-1]*size
                old=np.full(len(q),-1,dtype=int)
                cursor=0
                for i in order:
                    while cursor<cutoff[i]:
                        j=positions[cursor]
                        table[slot[j]]=j
                        cursor+=1
                    entry=table[slot[i]]
                    if entry>=0 and prefix[entry]==prefix[i]:
                        old[i]=entry
                pred=old>=0
                assert np.all(x[dst[old[pred]],4]+5<ts[pred])
                correct=pred & real & (lines[old]==lines)
                useful=correct & residual & (x[dst,6]>0)
                metrics={}
                for delta in (21,49,79):
                    timely=useful & (lead>=delta)
                    metrics["timely_"+str(delta)]=int(timely.sum())
                yield dict(name=n,trigger=trigger,depth=d,slots=size,queries=len(q),
                    reached=int(real.sum()),distinct_prefixes=len(np.unique(prefix[real])),
                    residual=int(residual.sum()),predicted=int(pred.sum()),correct=int(correct.sum()),
                    correct_residual=int(useful.sum()),**metrics,
                    lead_p50=round(float(np.median(lead[useful])),1) if useful.any() else "",
                    data_bytes=ceil(size*(1+2*d+42)/8))


if __name__=="__main__":
    rows=[r for n in ("radix4","radix_base") for r in sweep(n)]
    write(OUT/"prefix.csv",rows)
    for n in ("radix4","radix_base"):
        for s in (64,128,256):
            subset=[r for r in rows if r["name"]==n and r["trigger"]=="key_return" and r["slots"]==s]
            print(n,s,[(r["depth"],r["predicted"],r["timely_49"]) for r in subset])
