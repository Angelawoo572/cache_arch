"""Verify integer export for every score and separate history from ranking."""
from pathlib import Path
import csv
import subprocess
import numpy as np
from online_runs import write
from path_data import RAW, OUT, EVAL, TRAIN, TRACES, rows, read_config, opportunities
from path_family import image
from path_fit import ARMS, SEEDS, first, distinct
from temporal_fit import score, INVALID, target
from transfer_trials import installed


def check(name,x,arm,seed):
    config, ((gate,gc),(rank,rc)) = image(arm,seed)
    model=OUT/"models"/str(seed)/(arm+".txt")
    # Reuse the C++ verifier for the network section after the geometry.
    cfg=RAW/"verify.txt"
    cfg.write_text("1 1 1\n"+model.read_text().split("\n",1)[1])
    out=RAW/"verify.i32"
    subprocess.run([RAW/"probe","verify",cfg,RAW/"verify.bin",out],check=True)
    cpp=np.fromfile(out,"<i4").reshape(x.shape[:2]+(2,))
    g=score(gate,x[:,:,7:13])
    z=score(rank,x[:,:,7:])
    assert np.array_equal(g,cpp[:,:,0]) and np.array_equal(z,cpp[:,:,1])
    length=x[:,0,12].astype(int)
    m=length.sum()
    grants=g[:,0]>=gc
    valid=x[:,:,2]!=INVALID
    z[~valid]=-2**30
    pos=np.argsort(np.argsort(-z,axis=1,kind="stable"),axis=1)
    spacing=int(installed(seed,"b_only").read_text().split()[11])
    pick=valid & grants[:,None] & (pos<config[-1]) & (z>=rc)
    delay=first(len(gate[1]),len(rank[1]),length)[:,None]+spacing*pos
    timely=target(x,delay.astype("u8"))
    n,stall,_=distinct(x,pick & timely,arm)
    return dict(name=name,arm=arm,seed=seed,verified_scores=2*int(m),queries=len(x),
                real_hops=int(m),valid=int(valid.sum()),passed=int(grants.sum()),
                proposed=int(pick.sum()),distinct=n,pending=stall)


def main():
    cfg=read_config()
    replay,history=[],[]
    for name in [*TRAIN,*EVAL]:
        x,meta=rows(name,cfg)
        if name in EVAL:
            assert np.array_equal(x,np.load(RAW/(name+"_eval.npy")))
        x.tofile(RAW/"verify.bin")
        for arm in ARMS:
            for s in SEEDS:
                replay.append(check(name,x,arm,s))
        overwrite,old=rows(name,dict(cfg,age=0))
        n,stall=opportunities(x)
        a,prior=opportunities(overwrite)
        trace=np.memmap(TRACES/name/"trace.bin","<u8","r").reshape(-1,10)
        history.append(dict(name=name,early=int(name in TRAIN),loads=len(trace),
                            residual=int(trace[:,7].sum()),l1_callbacks=int(trace[:,3].sum()),
                            overwrite=a,overwrite_pending=prior,retained=n,retained_pending=stall,
                            overwrite_hits=len(overwrite),hits=len(x),overflow=meta["overflow"],
                            overwrite_writes=old["updates"],writes=meta["updates"],
                            dropped=meta["drops"],collisions=meta["collisions"]))
        print(name,a,n,meta["updates"])
    for f in ("verify.txt","verify.bin","verify.i32"):
        (RAW/f).unlink()
    write(OUT/"replay.csv",replay)
    write(OUT/"history.csv",history)


if __name__=="__main__":
    main()
