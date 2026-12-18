"""Estimate known target-page reuse, without granting a translation in gem5.

Use a hypothetical fully associative LRU over earlier retired load mappings.
The target is the true next node among linked residuals. This favors the
diagnostic table over an implemented field predictor with wrong guesses.
"""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from link_opportunity import links
from group_trials import read
from online_runs import write
from relay_inputs import TRACES, ROOT, OUT
from relay_fit import TRAIN
from relay_trials import TEST
from trace_io import read_trace


def inspect(n):
    fast,=[r for r in read(TRACES/n/"baselines.csv") if r["arm"]=="fast"]
    trace=np.memmap(TRACES/n/"trace.bin","<u8","r").reshape(-1,10)
    va=trace[:,1]
    pa=read_trace(ROOT/fast["run"]/"m5out"/"demands.bin","<u8").reshape(-1,2)[:,1]
    assert len(va)==len(pa) and np.array_equal(va&4032,pa&4032)
    starts=np.flatnonzero(np.r_[True,(va[1:]>>6)!=(va[:-1]>>6)])
    src,dst=starts[:-1],starts[1:]
    link=links(va,trace[:,9],src,dst)
    use=(link>=0)&(trace[dst,7]==1)&(trace[src,3]==1)&(trace[src,2]>0)
    src,dst=src[use],dst[use]
    order=np.argsort(trace[src,2],kind="stable")
    src,dst=src[order],dst[order]
    # The measured-window replay begins with empty translation tables.
    vpn=va>>12
    pfn=pa>>12
    cut=np.searchsorted(trace[:,4],trace[src,2],side="left")
    # Discard consecutive duplicate page updates. Every observed virtual page
    # has exactly one physical mapping within these single-process traces.
    pages,first,inv=np.unique(vpn,return_index=True,return_inverse=True)
    assert np.array_equal(pfn[first][inv],pfn)
    updates=np.flatnonzero(np.r_[True,vpn[1:]!=vpn[:-1]])
    end=np.searchsorted(updates,cut)
    stream=vpn[updates].tolist()
    target=vpn[dst].tolist()
    row=dict(name=n,virtual_pages=len(pages),page_deltas=len(np.unique(pfn[first]-pages)),
             contiguous_runs=int(1+np.count_nonzero((np.diff(pages)!=1)|(np.diff(pfn[first])!=1))),
             known_targets=len(src),ever_seen=int((first[inv[dst]]<cut).sum()))
    for size in (64,128,256,512,1024):
        m=OrderedDict()
        past=hits=0
        for v,i in zip(target,end.tolist()):
            while past<i:
                x=stream[past]
                if x in m:
                    m.move_to_end(x)
                else:
                    m[x]=None
                    if len(m)>size:
                        m.popitem(last=False)
                past+=1
            hits+=v in m
        row["hits_"+str(size)]=hits
    return row


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(inspect,[*TRAIN,*TEST]))
    write(OUT/"pages.csv",rows)
