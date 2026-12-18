"""One new search tree generated only after both choices were fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product

import np_runs
from relay_admission import selected, evaluate, setup, online, OUT, SEEDS
from temporal_inputs import extract
from temporal_trials import observe

NAME="tree_confirm"
ARGS="786432 4194304 614717 938533"
spec=dict(online.REGISTRY["micro_tree"],args=ARGS,
          binary="gem5_neural_prefetch/raw/workloads/micro/tree_shape")
online.REGISTRY["micro_"+NAME]=np_runs.REGISTRY["micro_"+NAME]=spec


def run(stage,jobs):
    setup()
    arm=selected()
    if stage=="capture":
        online.write(OUT/"confirm_controls.csv",observe(NAME))
        row=extract(NAME)
        row.update(args=ARGS,policy=arm)
        online.write(OUT/"confirm_input.csv",[row])
        return
    keys=list(product([NAME],["b_only","path_time",arm],SEEDS))
    with ThreadPoolExecutor(jobs) as pool:
        batch={pool.submit(evaluate,k):k for k in keys}
        for i,f in enumerate(as_completed(batch)):
            print(i+1,"/",len(batch),*batch[f],int(f.result()["cycles"]),"cycles")
    from relay_results import compare,summarize
    rows=compare(NAME,confirm=True)
    online.write(OUT/"confirm_live.csv",rows)
    summarize(rows,confirm=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["capture","run"])
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    run(a.stage,a.jobs)
