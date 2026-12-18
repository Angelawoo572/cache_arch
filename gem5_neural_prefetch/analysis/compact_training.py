"""Run the five training-only inputs as an appendix, outside the 35-input suite."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from compact_live import ROOT, OUT, SEEDS, TEST, online, setup, execute, stats
from compact_results import aggregate, macs
from query_inputs import TRAIN as KEYS
from query_results import verify_reference
from query_runs import captured, previous, installed, read
from relay_admission import TRAIN as MEMORY
from retain_results import load, recover, report, checked


def collect(name, runs, hashes):
    ref=load(f"micro_{name}__o0")
    nopf=verify_reference(name,ref)
    ident=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    fast=recover(captured(name)["fast"])
    before,wait=checked(fast,ref,ident)
    def total(k):
        return sum(fast[k+"_"+s] for s in ("stride","spp","btu"))
    rows=[]
    for seed in SEEDS:
        cur=runs[name,seed,"winner"]
        assert cur["model_sha256"]==hashes[seed]
        spec=json.loads((ROOT/cur["run"]/"complete.json").read_text())
        base=json.loads((ROOT/fast["run"]/"complete.json").read_text())
        for field in ("mode","warmup","measure","hold","outcomes","rob_and_fills"):
            assert spec[field]==base[field]
        def inputs(job):
            return {k:v for k,v in job["inputs"].items() if k!=job["gem5"]}
        assert inputs(spec)==inputs(base)
        cfg=Path(spec["args"][spec["args"].index("--neural-config")+1])
        original=previous(seed).read_text().splitlines()
        assert cfg.read_text().splitlines()[:len(original)]==original
        assert original[0]==installed(seed,"b_only").read_text().strip()
        after,pending=checked(cur,ref,ident)
        row=report(cur,fast,after,before,ref.miss,pending,wait)
        for k in ("gained","lost"):
            row[k+"_fast_pending"]=row.pop(k+"_b_pending")
        for k in ("ipc","dram"):
            row[k+"_vs_fast_pct"]=row.pop(k+"_vs_b_pct")
        row.update(train_input=1,suite="training",nopf_cycles=nopf,nopf_ipc=cur["roi_insts"]/nopf,
                   ipc_vs_nopf_pct=100*(nopf/cur["cycles"]-1),fast_cycles=fast["cycles"],
                   fast_ipc=fast["ipc"],fast_dram_bytes_per_ki=fast["dram_bytes_per_ki"],
                   fast_timely=row["reference_timely"],fast_rob_pending=fast["rob_pending"],
                   fast_run=fast["run"],fast_issued=total("issued"),fast_used=total("used"),
                   fast_late=total("late"),same_values=1,
                   manifest=online.digest(ROOT/cur["run"]/"complete.json"))
        row["learned_macs"]=macs(cur)
        for k in ("xlat_faults","controller_avg_write_queue",
                  "l1d_mshr_blocked_cycles_per_ki","dtb_rdMisses","dtb_rdAccesses"):
            row[k]=cur[k]
        row.update({k:v for k,v in cur.items() if k.startswith("learned_query_")})
        row.update(stats(cur))
        rows.append(row)
    return rows


if __name__=="__main__":
    setup()
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=10)
    opt=p.parse_args()
    names=[*MEMORY,*KEYS]
    assert len(set(names))==5 and not set(names).intersection(TEST)
    hashes={int(r["seed"]):r["sha256"] for r in read(OUT/"plans.csv") if r["arm"]=="winner"}
    runs=execute(list(product(names,SEEDS,["winner"])),opt.jobs)
    rows=[r for n in names for r in collect(n,runs,hashes)]
    online.write(OUT/"training_live.csv",rows)
    summary=[aggregate(n,[r for r in rows if r["name"]==n]) for n in names]
    online.write(OUT/"training.csv",summary)
