"""Choose the fill point and continuation limit on three early inputs only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean, mean

import online_runs as online
from group_trials import publish, read
from path_inputs import OUT as PREVIOUS
from path_data import EVAL
from relay_inputs import RAW, OUT, TRACES
from relay_fit import TRAIN
from temporal_trials import setup, SEEDS
from transfer_trials import build, installed
from transfer_inputs import length

TEST = ["cold_test", "list", "walk128", "walk_test", "walk64", "branch_test",
        "tree", "bucket_test", "hash", "walk_small", "csr", "stride"]
assert set(TEST)==set(EVAL)|{"cold_test","branch_test"}

# Last observation point, field count, demand continuations, jump continuations.
GRID = {
    "path_time": None,
    **{f"jump{d}": (3,1,0,d) for d in (1,4,16)},
    **{f"tap{l}_w{w}": (l,w,1,0) for l in (2,3) for w in (1,2)},
    **{f"chain{d}_w{w}": (3,w,d,d) for d in (4,16) for w in (1,2)}
}
# Decouple the continuation budget on an ordinary miss from the budget
# after a long temporal jump. Compare compact models on the same prefixes.
GRID.update({"split_w"+str(w):(3,w,1,16) for w in (1,2)})
GRID.update({"small_"+k:v for k,v in list(GRID.items()) if v})
STATS = ("cycles ipc dram_bytes_per_ki controller_avg_read_queue issue_full "
         "xlat_misses xlat_hits xlat_rejected learned_local_sent learned_use_local "
         "learned_macs learned_mac_a learned_mac_drops learned_jump_hits "
         "learned_relay_queries learned_relay_grants learned_relay_forks "
         "learned_relay_llc learned_relay_l2 learned_relay_proposals "
         "learned_relay_demand learned_relay_seed learned_relay_invalid "
         "learned_relay_full learned_relay_merged learned_relay_continued "
         "learned_relay_update_drops").split()


def prepare(n, arm, seed, screen=False, admission=None):
    window = f"micro_{n}__o0"
    if arm == "b_only":
        job = build(window, arm, seed)
    else:
        base = installed(seed, "b_only").read_text().rstrip()
        path = PREVIOUS/"models"/str(seed)/"path_time.txt"
        text = f"{base}\npath1 {path}\n"
        cfg = chosen() if admission is not None else arm
        if GRID[cfg]:
            field = OUT/"models"/str(seed)/("compact.txt" if cfg.startswith("small_") else "field.txt")
            config = " ".join(map(str,GRID[cfg]))
            text += f"relay1 {field} {config}\n"
            if admission is not None:
                text += "admitField %d %d\n" % admission
        folder = RAW/"configs"/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        publish(folder/(arm+".txt"), text)
        warm,measure = (100000,500000) if screen else length(window)
        job = online.request(window, arm, warm, measure, folder)
        job["args"] += ["--ml-dest","L2"]
        assert job["sha256"][str(path)] == online.digest(path)
        if GRID[cfg]:
            assert job["sha256"][str(field)] == online.digest(field)
        job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    job["hold"]="observe"
    return job


def one(key, stage, summary=False):
    n,arm,s=key
    j=prepare(n,arm,s,stage=="screen")
    tag="relay_screen" if stage=="screen" else "relay_live"
    row=online.run(j,tag,summary)
    row.update(name=n,seed=s,train_input=int(n in TRAIN))
    if arm not in ("path_time","b_only"):
        image="compact.txt" if arm.startswith("small_") else "field.txt"
        row["model_sha256"]=online.digest(OUT/"models"/str(s)/image)
    return row


def choose(rows):
    subset=[]
    for r in rows:
        row={k:r[k] for k in ("name","arm","seed","run")}
        row.update({k:r.get(k,0) for k in STATS})
        subset.append(row)
    index={(r["name"],r["arm"]):r for r in subset}
    result=[]
    for arm,config in GRID.items():
        group=[index[n,arm] for n in TRAIN]
        cols={n+"_pct":100*(r["ipc"]/index[n,"path_time"]["ipc"]-1)
              for n,r in zip(TRAIN,group)}
        gain=100*(geometric_mean(1+v/100 for v in cols.values())-1)
        result.append(dict(arm=arm,config=" ".join(map(str,config or ())),**cols,
                           geomean_pct=gain,mean_packets=mean(r["learned_local_sent"] for r in group)))
    winner=max((r for r in result if GRID[r["arm"]]),
               key=lambda r:(r["geomean_pct"],-r["mean_packets"],r["arm"].startswith("small_")))
    for r in result:
        r["selected"]=int(r is winner)
        print(r)
    online.write(OUT/"screen.csv",subset)
    online.write(OUT/"selection.csv",result)


def chosen():
    found,=[r["arm"] for r in read(OUT/"selection.csv") if r["selected"]=="1"]
    return found


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["screen","controls","live"])
    p.add_argument("--jobs",type=int,default=8)
    args=p.parse_args()
    setup()
    if args.stage=="screen":
        keys=[(n,a,SEEDS[0]) for n in TRAIN for a in GRID]
    elif args.stage=="controls":
        keys=[(n,a,s) for n in TEST for s in SEEDS for a in ("b_only","path_time")
              if n not in EVAL or s==SEEDS[0]]
    else:
        keys=[(n,chosen(),s) for n in TEST for s in SEEDS]
    order=sorted(keys,key=lambda k:k[0] not in ("walk_train","walk_test","walk128","walk64","cold_test","list"))
    with ThreadPoolExecutor(args.jobs) as pool:
        work={pool.submit(one,k,args.stage):k for k in order}
        done={}
        for i,f in enumerate(as_completed(work)):
            r=f.result()
            done[work[f]]=r
            print(i+1,"/",len(keys),*work[f],int(r["cycles"]),"cycles",
                  r.get("learned_local_sent",0),"A packets",r.get("learned_relay_proposals",0),"field proposals")
    if args.stage=="screen":
        choose([done[k] for k in keys])


if __name__=="__main__":
    main()
