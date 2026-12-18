"""Closed-loop validation of the two temporal path policies and Fast+B."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import online_runs as online
from path_inputs import RAW, OUT, TRACES
from path_data import EVAL
from temporal_trials import setup, SEEDS
from temporal_live import checked, report, CONTROL
from transfer_inputs import length
from transfer_trials import installed, build
from transfer_links import load
from group_trials import publish, read
from brain_overlap import live

ARMS = (CONTROL,"path_time","path_rob")
TAG = "path_live"


def prepare(name, arm, seed):
    window = f"micro_{name}__o0"
    if arm==CONTROL:
        job=build(window,arm,seed)
    else:
        image=OUT/"models"/str(seed)/(arm+".txt")
        folder=RAW/"descriptors"/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        base=installed(seed,CONTROL).read_text().rstrip()
        publish(folder/(arm+".txt"),f"{base}\npath1 {image}\n")
        job=online.request(window,arm,*length(window),folder)
        job["args"] += ["--ml-dest","L2"]
        job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd")
        assert job["sha256"][str(image)]==online.digest(image)
    job["hold"]="observe"
    return job


def one(key, summary):
    n,arm,s=key
    row=online.run(prepare(n,arm,s),TAG,summary)
    row.update(name=n,seed=s,train_input=0)
    if arm!=CONTROL:
        row["model_sha256"]=online.digest(OUT/"models"/str(s)/(arm+".txt"))
    if not summary:
        online.write(RAW/"live"/n/str(s)/(arm+".csv"),[row])
    return row


def matched(rows, names, seeds):
    index={(r["name"],r["arm"],r["seed"]):r for r in rows}
    for n in names:
        ref=load(f"micro_{n}__o0")
        ident=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
        controls={r["arm"]:r for r in read(TRACES/n/"baselines.csv")}
        for seed in seeds:
            control=index[n,CONTROL,seed]
            before,prior=checked(control,ref,ident)
            if seed==SEEDS[0]:
                shadow=controls[CONTROL]
                assert float(shadow["cycles"])==control["cycles"]
                assert np.array_equal(live(shadow,ident),before)
            for arm in ARMS:
                r=index[n,arm,seed]
                outcome,pending=(before,prior) if arm==CONTROL else checked(r,ref,ident)
                info=report(r,control,outcome,before,ref.miss,pending,prior)
                info["ipc_vs_fast_pct"]=100*(float(controls["fast"]["cycles"])/r["cycles"]-1)
                for k in ("retained","considered","updates","overflow"):
                    info["path_"+k]=r.get("learned_path_"+k,0)
                yield info


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--names",nargs="+",choices=EVAL,default=EVAL)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--summary",action="store_true")
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    setup()
    # Queue the longer serial walks early. Scheduling never enters the predictor.
    order=sorted(a.names,key=lambda n:n not in ("walk_test","walk64","walk128","list"))
    todo=[(n,arm,s) for s in a.seeds for n in order for arm in a.arms]
    rows=[]
    with ThreadPoolExecutor(a.jobs) as pool:
        futures=[pool.submit(one,k,a.summary) for k in todo]
        for fut in as_completed(futures):
            r=fut.result()
            rows.append(r)
            if not a.summary:
                print(len(rows),"/",len(todo),r["name"],r["seed"],r["arm"],int(r["cycles"]),
                      "cycles",r.get("learned_local_sent",0),"sent",flush=True)
    if a.summary:
        assert set(a.arms)==set(ARMS)
        path=(OUT/"live.csv" if set(a.names)==set(EVAL) and set(a.seeds)==set(SEEDS)
              else RAW/"partial.csv")
        online.write(path,list(matched(rows,a.names,a.seeds)))
        print("aligned",len(rows),path)
