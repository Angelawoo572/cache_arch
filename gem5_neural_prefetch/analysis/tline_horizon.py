"""Replay frozen scorers on the development tails. No weight or cutoff search."""
from collections import defaultdict
from hashlib import sha256
from statistics import mean, stdev
import subprocess

import numpy as np

from tline_data import RAW, OUT, TRAIN, read, samples, write


RUNS = ("full", "current", "last4", "last16", "last64")
OLD = 65536


def scores(row, model, a):
    data=np.column_stack([a["x"],a["c"].reshape(-1,32),a["edges"]])
    result=subprocess.run([RAW/"horizon",model],input=data.tobytes(),
                          check=True,capture_output=True)
    assert list(map(int,result.stderr.split()))==[int(row[k]) for k in ("macs","cycles")]
    v=np.frombuffer(result.stdout,dtype="<i4").reshape(len(a),len(RUNS),4)
    for col,window in enumerate((1,4,16,64),start=1):
        assert np.array_equal(v[:window,0],v[:window,col])
        # A finite window includes the present event except in cross attention.
        h=int(row["history"])
        limit={"mlp":1,"tcn":h,"self":h,"self2":h,"cross":h+1}.get(row["kind"])
        if limit is not None and window>=limit:
            assert np.array_equal(v[:,0],v[:,col])
    return v


def evaluate(row, model, a):
    # Match tline_fit.validate. Keep latency even when recurrent memory is erased.
    valid=(a["mask"][:,None]&(1<<np.arange(4)))!=0
    key,lead,service,residual,marginal,_=a["y"].transpose(2,0,1)
    eligible=(marginal>0)&(service>0)&(residual>0)
    reference=np.unique(key[eligible&(lead>=service+21)]).size
    old=a["age"]>OLD
    v=scores(row,model,a)
    for mode in (*RUNS,"drop_old"):
        raw=v[:,0 if mode=="drop_old" else RUNS.index(mode)]
        score=np.where(valid,raw.astype(np.int64),-2**40)
        rank=np.argsort(np.argsort(-score,kind="stable"),kind="stable")
        grant=valid&(rank<int(row["degree"]))&(score>=int(row["cut"]))
        if mode=="drop_old":
            grant[old]=False
        # Each granted candidate gets its own issue cycle. Preserve ordering
        # in the decision comparison, including when the address set is equal.
        decision=np.where(grant,rank,-1)
        timely=eligible&(lead>=service+4+int(row["cycles"])+rank)
        covered=np.unique(key[grant&timely])
        if mode=="full":
            base=decision
            full=covered
        yield mode,dict(events=len(a),old=int(old.sum()),reference=int(reference),
                        grants=int(grant.sum()),unique=len(covered),
                        gained=len(np.setdiff1d(covered,full,assume_unique=True)),
                        lost=len(np.setdiff1d(full,covered,assume_unique=True)),
                        same_decision=int((decision==base).all(1).sum()),
                        same_scores=int((raw==v[:,0]).all(1).sum()))


def summarize(groups):
    for (kind,name,mode),fits in groups.items():
        row=dict(kind=kind,name=name,mode=mode,seeds=len(fits))
        for k in fits[0]:
            values=[f[k] for f in fits]
            if k in ("events","old","reference"):
                assert len(set(values))==1
                row[k]=values[0]
            else:
                row[k]=round(mean(values),8)
                row[k+"_sd"]=round(stdev(values),8)
        yield row


def main():
    selected=read(OUT/"selected.csv")
    index={(r["kind"],r["seed"]):r for r in read(OUT/"plans.csv")}
    data={n:samples(n,1) for n in TRAIN}
    groups=defaultdict(list)
    for row in selected:
        kind,seed=row["kind"],row["seed"]
        model=OUT/f"models/{seed}/{kind}.txt"
        plan=index[kind,seed]
        assert row["inputs"]=="all" and sha256(model.read_bytes()).hexdigest()==plan["model"]
        assert plan["extension"].split()[-2:]==[row["cut"],row["degree"]]
        parts={n:dict(evaluate(row,model,a)) for n,a in data.items()}
        # Demand IDs are local to each input, so pool the deduplicated counts.
        parts["all"]={m:{k:sum(parts[n][m][k] for n in TRAIN) for k in parts[TRAIN[0]][m]}
                      for m in (*RUNS,"drop_old")}
        for name,modes in parts.items():
            for mode,r in modes.items():
                r["objective"]=2*r["unique"]/max(1,r["reference"]+r["grants"])
                r["delta_unique"]=r["unique"]-modes["full"]["unique"]
                r["delta_grants"]=r["grants"]-modes["full"]["grants"]
                r["delta_pp"]=100*(r["objective"]-modes["full"]["objective"])
                assert r["gained"]-r["lost"]==r["delta_unique"]
                groups[kind,name,mode].append(r)
        base=parts["all"]["full"]
        assert all(base[k]==int(row[k]) for k in ("unique","grants","reference"))
        assert abs(base["objective"]-float(row["objective"]))<1e-12
        print(kind,seed,"full replay matched",flush=True)
    write(OUT/"horizons.csv",list(summarize(groups)))


if __name__=="__main__":
    main()
