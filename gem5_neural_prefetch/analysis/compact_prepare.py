"""Build a validation frontier without using any evaluation input."""
from itertools import product
from pathlib import Path
import csv
import subprocess
from bst_capture import ROOT, online

RAW=ROOT/"raw/brain/compact"
OUT=ROOT/"measurement/brain/compact"
BUDGETS=(4096,8192,16384,24576)
RAW.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)


def replay(geometries,kind):
    plan=RAW/(kind+".txt")
    plan.write_text("".join(f"{b} {k} {p}\n" for b,k,p in geometries))
    args=[RAW/"examples",ROOT/"raw/brain/compare/tree.bin",
          ROOT/"raw/brain/temporal/tree/trace.bin",plan,kind]
    result=subprocess.check_output(args,cwd=RAW,text=True)
    rows=list(csv.DictReader(result.splitlines()))
    return [{k:v if k=="split" else int(v) for k,v in r.items()} for r in rows]


if __name__=="__main__":
    grid=[(b,k,p) for b,k,p in product(range(5,11), (2,3,4), range(5))
          if 8*(2**k-1)*2**b<=max(BUDGETS)]
    rows=replay(grid,"screen")
    selected={}
    for cap in BUDGETS:
        win=max((r for r in rows if r["bytes"]<=cap and r["disagree"]),
                key=lambda r:(r["oracle"],r["latest"],-r["bytes"]))
        geom=tuple(win[k] for k in ("bits","banks","precision"))
        selected[geom]=min(cap,selected.get(geom,cap))
        print(cap,win,flush=True)
    for r in rows:
        r["budget"]=selected.get(tuple(r[k] for k in ("bits","banks","precision")),0)
    online.write(OUT/"geometry.csv",rows)
    detail=replay(selected,"examples")
    online.write(OUT/"examples.csv",detail)
