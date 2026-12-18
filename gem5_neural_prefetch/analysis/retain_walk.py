"""Estimate timing headroom for key-triggered temporal jumps with continuation.

A post-hoc diagnostic. Query identities, layout and field selection are
supplied by the program. Data and service times come from the Fast trace.
At most eight walks are active and their reads are spaced by four cycles.
No model fitting, live feedback, bandwidth competition with Fast/B, duplicate
coalescing, cache simulation, wrong edges or online translation are simulated.
"""
import heapq
import numpy as np
from retain_prefix import extract, write, OUT

LEADS=(0,1,2,4,8,16)
CAPACITY=(64,128,256)
STEPS=(0,2,4,8)
HANDOFF=(21,49)


def timing(name,control=False):
    x,q,hops=extract(name)
    key_address=x[q,1].astype(np.int64)
    assert np.all(np.diff(key_address)==8)
    issue=x[q,5].astype(np.int64)
    svc=x[q,6].astype(np.int64)
    assert np.all(svc>0)
    if control:
        # The compiler keeps the root pointer. Its first memory operation
        # reads the selected child field. All fields are on the root line.
        assert np.all(hops[0]==q+2) and len(np.unique(x[q+1,1]>>6))==1
        hops=np.vstack([q+1,hops])
    valid=hops>=0
    assert not np.any(valid[1:] & ~valid[:-1])
    service=x[hops,6].astype(np.int64)
    assert np.all(service[valid]>0)
    demand=x[hops,5].astype(np.int64)
    gap=valid & (x[hops,7]>0)
    line=x[hops,1]>>6
    limit=valid.sum(axis=0)
    for anchor,dst in enumerate(hops):
        dep=anchor+1-int(control)
        if control and dep not in (0,4):continue
        prefix=x[q,9]>>(64-2*dep) if dep else np.zeros_like(q)
        idx=np.flatnonzero(dst>=0)
        writes=x[dst[idx],4].astype(np.int64)+5
        for lead in LEADS:
            # Only accesses after a previously observed stride. A future
            # key may be consumed after charging a request and its service.
            triggers=np.arange((max(LEADS) if control else lead)+2,len(q))
            src=triggers-lead
            assert np.all(key_address[triggers]==key_address[src]+lead*(key_address[src]-key_address[src-1]))
            ready=issue[src]+svc[triggers]+(5 if lead else 0)
            order=np.argsort(ready,kind="stable")
            when=ready[order]
            query=triggers[order]
            ends=np.searchsorted(writes,when,side="left")
            for size in ((256 if dep else 1,) if control else CAPACITY):
                slots=(prefix & (size-1)).astype(int)
                cache=[-1]*size
                cursor=0
                matched=[]
                for now,i,stop in zip(when,query,ends):
                    while cursor<stop:
                        k=idx[cursor]
                        cache[slots[k]]=k
                        cursor+=1
                    source=cache[slots[i]]
                    if source<0 or prefix[source]!=prefix[i]:continue
                    # Under the static layout every saved mapping must
                    # agree. This assertion never controls a prediction.
                    assert dst[i]>=0 and line[anchor,source]==line[anchor,i]
                    matched.append((int(now),int(i)))
                if control:
                    # Hold queries and the final reachable depth fixed.
                    # Use the same initial handoff even at the root.
                    for extra_delay in (0,6,16,35,49):
                        counts=execute(matched,anchor,49,len(hops)-anchor-1,
                                       service,demand,gap,limit,extra_delay)
                        issued,launch,dropped,timely,covered,extra=counts
                        yield dict(name=name,slots=size,depth=dep,lead=lead,extra_delay=extra_delay,
                                   queries=len(query),key_reads=len(query) if lead else 0,
                                   matches=len(matched),started=launch,full=dropped,reads=issued,
                                   residual_reads=covered,timely=timely,from_following=extra,
                                   possible=int(gap[:,query].sum()))
                    continue
                for delay in HANDOFF:
                    for steps in STEPS:
                        issued,launch,dropped,timely,covered,extra=execute(
                            matched,anchor,delay,steps,service,demand,gap,limit)
                        yield dict(name=name,slots=size,depth=dep,lead=lead,steps=steps,
                                   delay=delay,queries=len(query),key_reads=len(query) if lead else 0,
                                   matches=len(matched),started=launch,full=dropped,reads=issued,
                                   residual_reads=covered,timely=timely,from_following=extra)


def execute(matches,anchor,delay,steps,service,demand,gap,limit,extra_delay=0):
    # Key lookahead occupies an independent, ideal regular stream. Walks
    # pay shared issue spacing, eight slots and observed per-line service.
    # The next pointer can only leave after the preceding line has returned.
    waiting=[]
    done=[]
    launch=drops=issued=timely=covered=extra=port=0
    def advance(up_to):
        nonlocal issued,port,covered,extra,timely
        while waiting and max(waiting[0][0],port)<=up_to:
            at,i,d=heapq.heappop(waiting)
            sent=max(at,port)
            port=sent+4
            ready=sent+int(service[d,i])
            issued+=1
            if gap[d,i]:
                covered+=1
                if ready<=int(demand[d,i]):
                    timely+=1
                    extra+=int(d>anchor)
            if d+1<limit[i] and d<anchor+steps:
                # Two cycles for field extraction and five for address
                # calculation, translation hit and filtering.
                heapq.heappush(waiting,(ready+7+extra_delay,i,d+1))
            else:
                heapq.heappush(done,ready)
    for at,i in matches:
        advance(at)
        while done and done[0]<=at:heapq.heappop(done)
        if len(waiting)+len(done)>=8:
            drops+=1
            continue
        launch+=1
        heapq.heappush(waiting,(at+delay,i,anchor))
    advance(float("inf"))
    return issued,launch,drops,timely,covered,extra


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--root",action="store_true")
    args=p.parse_args()
    rows=[]
    for n in ("radix4","radix_base"):
        if args.root:
            rows.extend(timing(n,control=True))
            continue
        result=list(timing(n))
        rows.extend(result)
        for lead in LEADS:
            trial=[r for r in result if r["lead"]==lead and r["slots"]==256 and r["delay"]==49]
            print(max(trial,key=lambda r:(r["timely"],-r["reads"])),flush=True)
    write(OUT/("walk_root.csv" if args.root else "walk_headroom.csv"),rows)
