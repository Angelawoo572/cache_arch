"""Check ambiguity and translation directly on full-length training windows.

Frozen field MLP, observation points, depth limits, B and temporal model.
Use the same selection metric as the short sweep. Retain every attempted row.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from statistics import geometric_mean, mean

from relay_trials import TRAIN, TEST, SEEDS, STATS, OUT, chosen, online, prepare, read, setup

POLICY = {"path_time":None, "both":(0,0), "hot":(0,1), "single":(1,0), "single_hot":(1,1)}
EXTRA = ["learned_relay_miss_drops","learned_relay_ambiguous"]


def evaluate(key,summary=False):
    name,arm,seed=key
    j=prepare(name,arm,seed,admission=POLICY.get(arm))
    row=online.run(j,"relay_admission",summary)
    row.update(name=name,seed=seed)
    if POLICY.get(arm) is not None:
        image="compact.txt" if chosen().startswith("small_") else "field.txt"
        row["model_sha256"]=online.digest(OUT/"models"/str(seed)/image)
    return row


def pick(group):
    index={(r["name"],r["arm"]):r for r in group}
    table=[]
    for arm in POLICY:
        rows=[index[n,arm] for n in TRAIN]
        scores={n+"_pct":100*(r["ipc"]/index[n,"path_time"]["ipc"]-1) for n,r in zip(TRAIN,rows)}
        gain=100*(geometric_mean(1+v/100 for v in scores.values())-1)
        table.append(dict(arm=arm,**scores,geomean_pct=gain,
                          mean_packets=mean(r["learned_local_sent"] for r in rows)))
    winner=max(table,key=lambda x:(x["geomean_pct"],-x["mean_packets"]))
    for r in table:
        r["selected"]=int(r is winner)
        print(r)
    online.write(OUT/"admission_selection.csv",table)


def selected():
    arm,=[r["arm"] for r in read(OUT/"admission_selection.csv") if r["selected"]=="1"]
    return arm


def run(stage,jobs):
    setup()
    if stage=="train":
        keys=list(product(TRAIN,POLICY,[SEEDS[0]]))
    elif stage=="test":
        keys=list(product(TEST,[selected()],SEEDS))
    else:
        keys=list(product(TEST,["both"],[SEEDS[0]]))
    with ThreadPoolExecutor(jobs) as pool:
        futures={pool.submit(evaluate,k):k for k in keys}
        rows={}
        for i,f in enumerate(as_completed(futures)):
            result=f.result()
            row={k:result.get(k,0) for k in ["name","arm","seed","run",*STATS,*EXTRA]}
            rows[futures[f]]=row
            print(i+1,"/",len(keys),*futures[f],int(row["cycles"]),"cycles",
                  row["learned_local_sent"],"issued",row["learned_relay_miss_drops"],"cancelled")
    if stage=="train":
        group=[rows[k] for k in keys]
        online.write(OUT/"admission_train.csv",group)
        pick(group)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","test","verify"])
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    run(a.stage,a.jobs)
