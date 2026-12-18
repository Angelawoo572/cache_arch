"""Observed comparison edges and query readiness in four Fast executions."""
import subprocess
import numpy as np
from bst_capture import OUT,RAW,ROOT,TREES,online
from query_runs import read
COLS=("qid depth index addr pivot compare key writer pc memory wb retired "
      "lo hi scale support field prior predicted lt gt flip compare_pc epoch").split()


def load(name):
    x=np.memmap(RAW/(name+".bin"),"<u8","r").reshape(-1,len(COLS))
    a={k:r for k,r in zip(COLS,x.T)}
    t=np.memmap(ROOT/"raw/brain/temporal"/name/"trace.bin","<u8","r").reshape(-1,10)
    a["root"]=np.flatnonzero(a["depth"]==0)
    a["first"]=a["root"][a["qid"].astype(int)-1]
    idx=a["index"]
    assert np.array_equal(t[idx,1],a["addr"])
    a["issue"]=t[idx,5].astype("i8")
    a["service"]=t[idx,6].astype("i8")
    a["residual"]=t[idx,7].astype(bool)
    a["pending"]=t[idx,8]
    a["deadline"]=a["issue"]-a["service"]
    return a,t


def measures(name):
    a,t=load(name)
    for src in (0,1):
        mask=a["memory"]==src
        valid=mask & (a["depth"]>0)
        trained=valid & (a["prior"]>0)
        correct=trained & (a["predicted"]==a["field"])
        miss=mask & a["residual"] & (a["issue"]>0) & (a["service"]>0)
        roots=a["root"][mask[a["root"]]]
        record=dict(name=name,source="load" if src else "register",queries=len(roots),
            writer_pcs=len(set(a["pc"][roots])),edges=int(valid.sum()),calibrated=int(trained.sum()),
            correct=int(correct.sum()),accuracy_pct=100*correct.sum()/max(trained.sum(),1),
            left_bytes=int(a["lt"][-1]),right_bytes=int(a["gt"][-1]),
            signed=int(bool(a["flip"][-1])),all_residual=int(t[:,7].sum()),
            linked_residual=int((mask & a["residual"]).sum()),timed=int(miss.sum()),
            pending=int(a["pending"][miss].sum()))
        for key,clock in (("writer_wb",a["wb"]),("writer_retire",a["retired"]),
                          ("first_compare",a["compare"][a["first"]]),
                          ("parent_compare",np.where(a["depth"],np.roll(a["compare"],1),0))):
            ok=miss & (clock>0)
            slack=(a["deadline"]-clock.astype("i8"))[ok]
            lead=(a["issue"]-clock.astype("i8"))[ok]
            fields=dict(observed=len(slack),median_lead=float(np.median(lead)),
                        median_slack=float(np.median(slack)),
                        timely=int((slack>=0).sum()),after32=int((slack>=32).sum()))
            record.update((key+"_"+k,v) for k,v in fields.items())
        yield record


if __name__=="__main__":
    results=[]
    for r in read(OUT/"capture.csv"):
        n=r["name"]
        subprocess.run([RAW/"extract",ROOT/r["run"]/"m5out/operands.bin",
                        ROOT/"raw/brain/temporal"/n/"trace.bin",RAW/(n+".bin"),r["period"]],check=True)
        results.extend(measures(n))
    online.write(OUT/"availability.csv",results)
