"""New indirect and radix tests after fitting. No case name enters the predictor."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from itertools import product
import np_runs
from retain_runs import OUT, SEEDS, online, one, setup
from temporal_trials import baseline, observe
from temporal_inputs import extract

CASES={"radix4":("trie","524289 262144 88172645463325252 1442695040888963407"),
       "index2":("multilevel","1048576 2 1 88172645463325252"),
       "index1":("multilevel","1048576 1 1 88172645463325252"),
       "radix_base":("trie_base","524289 262144 88172645463325252 1442695040888963407")}
for n,(binary,args) in CASES.items():
    spec=dict(online.REGISTRY["micro_list"],args=args,
              binary="gem5_neural_prefetch/raw/workloads/micro/"+binary)
    online.REGISTRY["micro_"+n]=np_runs.REGISTRY["micro_"+n]=spec
ARMS=["b_only","gru","cross","gnn","lstm"]


def simulate(key,summary=False):
    n,a,s=key
    if a=="b_only":
        r=baseline(n,a,s,summary=summary)
        r.update(name=n,train_input=0)
        return r
    return one(key,summary)


def capture(names):
    for n in names:
        print("Capturing",n,flush=True)
        observe(n)
        data=extract(n)
        assert data["same_values"]
        online.write(OUT/(n+"_input.csv"),[data])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("capture","test"))
    parser.add_argument("--names",nargs="+",default=list(CASES))
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=parser.parse_args()
    setup()
    if args.mode=="capture":
        capture(args.names)
    else:
        tasks=[(n,a,s) for s,n,a in product(args.seeds,args.names,args.arms)]
        with ThreadPoolExecutor(args.jobs) as pool:
            fs={pool.submit(simulate,t):t for t in tasks}
            for i,f in enumerate(as_completed(fs)):
                r=f.result()
                print(i+1,"/",len(tasks),*fs[f],int(r["cycles"]),r.get("learned_jump_hits",0),flush=True)
