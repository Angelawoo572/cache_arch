"""Post-hoc intervention on old path reads. Use only for evaluating the fitted models."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from statistics import mean,stdev
import numpy as np
from retain_runs import build, one, online, OUT, SEEDS, read, setup
from relay_results import checked, load

# The longest cutoff in the independent age diagnostic. No inference parameter
# is learned here and none of the original jobs enables this switch.
CAP=max(int(r["max_age_loads"]) for r in read(OUT/"distance_cuts.csv"))
CASES=[("unseen_walk","gru"),("unseen_tree","gru"),("unseen_tree","cross")]


def trial(key,verify=False):
    n,a,s,cap=key
    job=build(n,a,s,cap)
    return online.run(job,"retain_age",verify)


def compare():
    normal=os.environ["GEM5_BIN"]
    rows=[]
    totals=[]
    for n,a in CASES:
        ref=load(f"micro_{n}__o0")
        ids=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
        for seed in SEEDS:
            base=one((n,a,seed),True)
            b,p=checked(base,ref,ids)
            try:
                os.environ["GEM5_BIN"]=os.environ["RETAIN_AGE_BIN"]
                if seed==SEEDS[0]:
                    shadow=trial((n,a,seed,0),True)
                    assert shadow["cycles"]==base["cycles"]
                    assert all(np.array_equal(x,y) for x,y in zip((b,p),checked(shadow,ref,ids)))
                mask=trial((n,a,seed,CAP),True)
            finally:
                os.environ["GEM5_BIN"]=normal
            t,q=checked(mask,ref,ids)
            gained=int((ref.miss & (b==0) & (t!=0)).sum())
            lost=int((ref.miss & (b!=0) & (t==0)).sum())
            rows.append(dict(name=n,arm=a,seed=seed,max_age_loads=CAP,run=base["run"],
                      masked_run=mask["run"],replica=shadow["run"] if seed==SEEDS[0] else "",
                      masked_reads=mask["learned_path_old_masked"],all_cycles=base["cycles"],
                      masked_cycles=mask["cycles"],cycles_saved=mask["cycles"]-base["cycles"],
                      all_vs_masked_pct=100*(mask["cycles"]/base["cycles"]-1),
                      gained=gained,lost=lost,net=gained-lost,
                      pending_saved=int(q.sum())-int(p.sum()),
                      local_extra=base.get("learned_local_sent",0)-mask.get("learned_local_sent",0),
                      dram_pct=100*(base["dram_bytes_per_ki"]/mask["dram_bytes_per_ki"]-1)))
        g=rows[-len(SEEDS):]
        d=dict(name=n,arm=a,fits=len(g))
        for k in ("masked_reads","cycles_saved","all_vs_masked_pct","gained","lost","net",
                  "pending_saved","local_extra","dram_pct"):
            values=[r[k] for r in g]
            d[k]=mean(values)
            if k in ("all_vs_masked_pct","net"):d[k+"_sd"]=stdev(values)
        d["wins"]=sum(r["cycles_saved"]>0 for r in g)
        print(d,flush=True)
        totals.append(d)
    online.write(OUT/"age_live.csv",rows)
    online.write(OUT/"age_effects.csv",totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summary",action="store_true")
    parser.add_argument("--jobs",type=int,default=3)
    args=parser.parse_args()
    setup()
    if args.summary:
        compare()
    else:
        os.environ["GEM5_BIN"]=os.environ["RETAIN_AGE_BIN"]
        keys=[(n,a,s,CAP) for n,a in CASES for s in SEEDS]
        keys.extend((n,a,SEEDS[0],0) for n,a in CASES)
        keys.sort(key=lambda x:(x[0]!="unseen_walk",x[3]!=0))
        with ThreadPoolExecutor(args.jobs) as pool:
            tasks={pool.submit(trial,k):k for k in keys}
            for i,f in enumerate(as_completed(tasks)):
                r=f.result()
                print(i+1,"/",len(tasks),*tasks[f],int(r["cycles"]),r.get("learned_path_old_masked",0))
