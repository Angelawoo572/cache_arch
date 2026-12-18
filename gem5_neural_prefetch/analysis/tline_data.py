"""Select historical destinations on development traces before fitting neural weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from itertools import product
from pathlib import Path
import subprocess
from statistics import mean

import numpy as np

from brain_overlap import live
from online_runs import write
from query_runs import ROOT, read
from relay_admission import TRAIN as TEMP
from query_inputs import TRAIN as QUERY

TRAIN=tuple(TEMP)+tuple(QUERY)
RAW=ROOT/"raw/brain/timeline"
OUT=ROOT/"measurement/brain/timeline"
TRACE=ROOT/"raw/brain/temporal"
COMPACT=OUT.parent/"compact"
HORIZON=4096
SHAPES=((2,1),(4,2),(6,2),(8,4),(12,4))
GEOM=list(product((64,128,256,512),SHAPES,range(3)))
DTYPE=np.dtype([("time","<u8"),("age","<u8"),("x","u1",16),("c","u1",(4,8)),
                ("edges","u1",2),("part","u1"),("mask","u1"),("pad","u1",4),
                ("y","<u8",(4,6))])
assert DTYPE.itemsize==264


def auxiliary(n):
    a=np.memmap(TRACE/n/"trace.bin",dtype="<u8",mode="r").reshape(-1,10)
    ref=a[:,:2]
    # Compare to actual outcomes of the prior complete predictor at its first
    # fit. Exclude previous rescues from the incremental target.
    row,=[r for r in read(COMPACT/"training_live.csv") if r["name"]==n and r["seed"]=="811"]
    residual=(live(row,ref)!=0)&(a[:,7]>0)
    residual.astype("u1").tofile(RAW/(n+".u8"))
    print(n,len(a),"loads",int(residual.sum()),"not timely with prior system",flush=True)


def probe(task):
    n,number,config,dump=task
    todo=RAW/f"{n}_{number}.cfg"
    todo.write_text("".join(f"{i} {int(dump)} {s} {a} {b} {p}\n" for i,(s,(a,b),p) in config))
    table=subprocess.check_output([RAW/"probe",TRACE/n/"trace.bin",RAW/(n+".u8"),
                                   str(HORIZON),todo,RAW/(n+"_")],text=True)
    return [dict(name=n,**{k:int(v) for k,v in r.items()}) for r in csv.DictReader(io.StringIO(table))]


def chosen():
    r,=[r for r in read(OUT/"geometry.csv") if int(r["chosen"])]
    return r


def samples(name,split):
    a=np.fromfile(RAW/(name+"_chosen.bin"),dtype=DTYPE)
    return a[a["part"]==split]


def main(jobs):
    RAW.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(auxiliary,TRAIN))
        tasks=[(n,i,list(enumerate(GEOM))[i::4],False) for n in TRAIN for i in range(4)]
        rows=[r for batch in pool.map(probe,tasks) for r in batch]
        write(OUT/"geometry_detail.csv",rows)
        valid=[r for r in rows if r["split"]==1]
        denom={n:max(r["retained"] for r in valid if r["name"]==n) for n in TRAIN}
        print("Validation ceiling by training input",denom,flush=True)
        summary=[]
        for t,(s,(a,b),p) in enumerate(GEOM):
            detail={r["name"]:r for r in valid if r["tag"]==t}
            by_program={n:r["retained"] for n,r in detail.items()}
            # Equal input credit. Among equal reach prefer fewer bits and shorter paths.
            score=mean(by_program[n]/d for n,d in denom.items() if d)
            summary.append(dict(tag=t,slots=s,first=a,spacing=b,replacement=p,
                                score=score,**by_program))
        best=max(summary,key=lambda r:(r["score"],-r["slots"],-r["first"]-3*r["spacing"]))
        for r in summary:
            r["chosen"]=int(r["tag"]==best["tag"])
        write(OUT/"geometry.csv",summary)
        print("Selected",best,flush=True)
        todo=[(n,"chosen",[("0",GEOM[best["tag"]])],True) for n in TRAIN]
        for task,batch in zip(todo,pool.map(probe,todo)):
            n=task[0]
            (RAW/(n+"_0.bin")).replace(RAW/(n+"_chosen.bin"))
            for part in batch:
                v=samples(n,part["split"])
                assert len(v)==part["matches"]
                print(n,part["split"],len(v),part["retained"],part["old"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=10)
    main(parser.parse_args().jobs)
