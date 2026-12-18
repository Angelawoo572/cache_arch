"""Replay-only controls for comparison discovery, timing and integer parity."""
import subprocess
import numpy as np
from bst_fit import features,score
from bst_measure import load,read,OUT,ROOT,RAW,online,COLS
from bst_capture import SEEDS


def replay(row):
    n=row["name"]
    a,t=load(n)
    tmp=RAW/(n+"_permuted.bin")
    subprocess.run([RAW/"extract",ROOT/row["run"]/"m5out/operands.bin",
                    ROOT/"raw/brain/temporal"/n/"trace.bin",tmp,row["period"],"56"],check=True)
    b=dict(zip(COLS,np.memmap(tmp,"<u8","r").reshape(-1,len(COLS)).T))
    for k in ("index","qid","writer","support","epoch"):
        assert np.array_equal(a[k],b[k]),(n,k)
    edges=(a["depth"]>0)&(a["prior"]>0)
    assert np.array_equal(a["field"][edges]^56,b["field"][edges])
    assert np.array_equal(a["predicted"][edges]^56,b["predicted"][edges])
    # Perturb only the query at scoring time. Keep the original trained map
    # and the original observed path fixed. Never feed random values to gem5.
    i=np.flatnonzero(edges)
    p=a["pivot"][i-1]^a["flip"][i-1]
    less,greater=a["lt"][i-1],a["gt"][i-1]
    def choice(q):
        return np.where((q^a["flip"][i-1])>p,greater,less)
    assert np.array_equal(choice(a["key"][i]),a["predicted"][i])
    correct=a["predicted"][i]==a["field"][i]
    for tag in (0,1):
        keep=a["memory"][i]==tag
        roots=a["root"][(a["memory"][a["root"]]==tag)&(a["wb"][a["root"]]>0)]
        delay=a["compare"][roots]-a["wb"][roots]
        vals=[]
        for seed in SEEDS:
            rand=np.random.default_rng(seed).bit_generator.random_raw(len(a["root"]))
            y=choice(rand[a["qid"][i]-1])
            vals.append(100*np.mean(y[keep]==a["field"][i][keep]))
        yield dict(name=n,source="load" if tag else "register",
                   trials=int(keep.sum()),correct_pct=100*np.mean(correct[keep]),
                   random_pct=np.mean(vals),random_sd=np.std(vals,ddof=1),
                   permuted_correct_pct=100*np.mean((b["predicted"][i]==b["field"][i])[keep]),
                   permuted_lt=int(b["lt"][-1]),permuted_gt=int(b["gt"][-1]),
                   median_wb_to_compare=np.median(delay),p95_wb_to_compare=np.percentile(delay,95))


def parity():
    a,t=load("tree")
    i=np.flatnonzero(a["depth"]>0)
    x=features(a,i)
    # Keep 64-bit interval endpoints exact when stacking the signed timing column.
    d=np.column_stack((a["depth"][i],a["lo"][i],a["hi"][i],a["compare"][i]-
                       a["compare"][a["first"][i]],a["memory"][i],a["service"][i].astype("<u8")))
    paths=sorted((OUT/"models").glob("*/b*.txt"))
    assert len(paths)==20
    result=subprocess.run([RAW/"check",*paths],input=d.tobytes(),capture_output=True,check=True)
    observed=np.frombuffer(result.stdout,dtype="<i4").reshape(len(x),len(paths))
    for j,path in enumerate(paths):
        w=np.loadtxt(path,skiprows=1,dtype=int,ndmin=2)
        net=(w[:,2:].T,w[:,0],w[:,1])
        assert np.array_equal(score(net,x),observed[:,j]),path
        yield dict(model=str(path.relative_to(OUT)),scores=len(x),mismatches=0)


if __name__=="__main__":
    online.write(OUT/"perturb.csv",[d for r in read(OUT/"capture.csv") for d in replay(r)])
    online.write(OUT/"parity.csv",list(parity()))
