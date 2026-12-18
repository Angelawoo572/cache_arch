"""Run B unchanged with the previous A, memory variants, or new path scorers."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from statistics import mean,geometric_mean
from group_trials import publish, read
from retain_inputs import ROOT, RAW, OUT, online, EVAL, TRAIN, SEEDS, setup
from relay_trials import PREVIOUS, OUT as FIELD, GRID, chosen
from relay_admission import POLICY,selected
from transfer_trials import installed
from transfer_inputs import length

CONTROL="previous"
IMAGES={"rank":"memory.txt","neural":"alternate.txt"}
from retain_nets import KINDS as ARCH, FIXED


def config():
    row,=[r for r in read(OUT/"retention.csv") if int(r["chosen"])]
    return row["arm"]


def build(n,arm,seed,mask=0):
    base=installed(seed,"b_only").read_text().rstrip()
    model=PREVIOUS/"models"/str(seed)/"path_time.txt"
    op="path1"
    if arm in ARCH:
        model=OUT/"models"/str(seed)/(arm+".txt")
        op="rankPath"
    text=f"{base}\n{op} {model}\n"
    policy=config() if arm in ARCH else arm
    if policy in IMAGES:
        text+=f"retainRows {OUT/IMAGES[policy]}\n"
    field=FIELD/"models"/str(seed)/"compact.txt"
    text+=f"relay1 {field} "+" ".join(map(str,GRID[chosen()]))+"\n"
    text+="admitField %d %d\n"%POLICY[selected()]
    if policy!=CONTROL:
        text+="memoField\n"
    folder=RAW/"configs"/str(seed)
    if mask:
        folder=folder/("age"+str(mask))
        text+=f"observePathAge {mask}\n"
    folder.mkdir(exist_ok=True,parents=True)
    publish(folder/(arm+".txt"),text)
    name="micro_"+n+"__o0"
    job=online.request(name,arm,*length(name),folder)
    # The later build adds dispatch for nine new datapaths. Existing jobs
    # remain bound to their own simulator. A clean rerun can use one build.
    if arm in ARCH and arm not in FIXED and os.getenv("RETAIN_EXTRA_BIN"):
        extra=Path(os.environ["RETAIN_EXTRA_BIN"]).resolve()
        del job["inputs"][job["gem5"]]
        meta=extra.stat()
        job["gem5"]=str(extra)
        job["inputs"][str(extra)]=[meta.st_size,meta.st_mtime_ns,meta.st_ctime_ns,meta.st_ino]
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    assert all(job["sha256"][str(x)]==online.digest(x) for x in (model,field))
    return job


def one(key,summary=False):
    n,arm,s=key
    job=build(*key)
    row=online.run(job,"retain_live",summary)
    row.update(name=n,seed=s,train_input=int(n in TRAIN))
    return row


def summarize(arms,tag):
    keys=list(product(TRAIN,arms,[SEEDS[0]]))
    rows={k[:2]:one(k,True) for k in keys}
    names=("name arm seed cycles ipc run dram_bytes_per_ki controller_avg_read_queue "
           "learned_macs learned_mac_a learned_mac_indicator learned_mac_drops learned_memo_hits "
           "learned_jump_lookups learned_jump_hits learned_jump_grants learned_jump_proposed "
           "learned_local_sent learned_use_local learned_path_retained learned_path_updates "
           "learned_jump_write_drops xlat_hits xlat_misses issue_full").split()
    online.write(OUT/(tag+"_runs.csv"),[{k:r.get(k,0) for k in names} for r in rows.values()])
    data=[]
    for arm in arms:
        group=[rows[n,arm] for n in TRAIN]
        ratio={n+"_pct":100*(rows[n,CONTROL]["cycles"]/r["cycles"]-1) for n,r in zip(TRAIN,group)}
        gain=100*(geometric_mean(1+v/100 for v in ratio.values())-1)
        data.append(dict(arm=arm,**ratio,geomean_pct=gain,mean_macs=mean(r["learned_macs"] for r in group)))
    best=max(data,key=lambda r:(r["geomean_pct"],-r["mean_macs"]))
    for r in data:
        r["chosen"]=int(r is best)
        print(r)
    online.write(OUT/(tag+".csv"),data)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["memory","architecture","verify","test","summarize"])
    p.add_argument("--jobs",type=int,default=10)
    p.add_argument("--arms",nargs="+")
    a=p.parse_args()
    setup()
    if a.stage=="summarize":
        summarize(a.arms,"choice" if "neural" in a.arms else "all_models")
        return
    if a.stage=="verify":
        keys=list(product(EVAL,[CONTROL],SEEDS[:1]))
    elif a.stage=="test":
        keys=list(product(EVAL,a.arms,SEEDS))
    else:
        keys=list(product(TRAIN,a.arms,SEEDS[:1]))
    slow={"walk_train","walk_test","walk128","walk64","list","cold_test","unseen_walk"}
    keys.sort(key=lambda k:(k[2],k[0] not in slow))
    with ThreadPoolExecutor(a.jobs) as pool:
        pending={pool.submit(one,k):k for k in keys}
        for i,f in enumerate(as_completed(pending)):
            r=f.result()
            print(i+1,"/",len(keys),*pending[f],int(r["cycles"]),"cycles",r.get("learned_memo_hits",0),"reuse")
    if a.stage=="architecture":
        summarize([CONTROL,*a.arms],"architectures")


if __name__=="__main__":
    main()
