"""Independent keys, layouts, permutations and fan-outs. Only register workloads here."""
from concurrent.futures import ThreadPoolExecutor
import np_runs
import retain_transfer
from retain_runs import EVAL, online, setup
from temporal_inputs import extract
from temporal_trials import observe

OUT=online.STUDY/"measurement/brain/query"
RAW=online.STUDY/"raw/brain/query"
CASES={
    "key_train4":("query_fork","262145 262144 4 1 0 0 239927 885629"),
    "key_train2":("query_fork","131073 262144 2 3 1 1 775933 813997"),
    "key_new4":("query_fork","786433 262144 4 3 1 3 930293 991897"),
    "key_new2":("query_fork","393217 262144 2 0 0 0 569831 853801"),
}
TRAIN=["key_train4","key_train2"]
TEST=["key_new4","key_new2",*retain_transfer.CASES,*EVAL]
for n,(binary,args) in CASES.items():
    spec=dict(online.REGISTRY["micro_list"],args=args,
              binary="gem5_neural_prefetch/raw/workloads/micro/"+binary)
    online.REGISTRY["micro_"+n]=np_runs.REGISTRY["micro_"+n]=spec

def capture(n):
    print("capture",n,flush=True)
    observe(n)
    d=extract(n)
    assert d["same_values"]
    online.write(OUT/(n+"_input.csv"),[d])

if __name__=="__main__":
    setup()
    for folder in (OUT,RAW):folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(capture,CASES))
