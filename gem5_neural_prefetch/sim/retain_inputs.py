"""Two new geometries, used only for reporting."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import np_runs
import online_runs as online
from relay_confirm import NAME
from relay_admission import evaluate, selected, SEEDS, setup, TRAIN, TEST
from temporal_trials import observe
from temporal_inputs import extract

ROOT=online.STUDY
OUT=ROOT/"measurement/brain/retain"
RAW=ROOT/"raw/brain/retain"
NEW={"unseen_walk":("list","shuffle","114688 64 5228671"),
     "unseen_tree":("tree","tree_shape","393216 4194304 726521 1192783")}
for name,(source,binary,args) in NEW.items():
    spec=dict(online.REGISTRY["micro_"+source],args=args,
              binary="gem5_neural_prefetch/raw/workloads/micro/"+binary)
    online.REGISTRY["micro_"+name]=np_runs.REGISTRY["micro_"+name]=spec
EVAL=[*TEST,NAME,*NEW]


def capture(n):
    print(n,"start",flush=True)
    rows=observe(n)
    case=extract(n)
    with ThreadPoolExecutor(10) as pool:
        paired=list(pool.map(evaluate,product([n],["b_only",selected()],SEEDS)))
    print(n,"checked",len(paired),flush=True)
    return case,rows,paired


if __name__=="__main__":
    setup()
    OUT.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        cases=list(pool.map(capture,NEW))
    online.write(OUT/"inputs.csv",[c[0] for c in cases])
    online.write(OUT/"references.csv",[r for c in cases for r in c[1]])
    online.write(OUT/"fresh.csv",[{k:r[k] for k in ("name","seed","arm","run","cycles")} for c in cases for r in c[2]])
