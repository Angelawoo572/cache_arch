"""Verify archived controls and compare each full execution at matched load identities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from relay_results import checked, service, load, live, report, OLD, TRACES
from retain_runs import (one, selected, setup, OUT, FIELD, ROOT, SEEDS, EVAL,
                         online, read, CONTROL, installed)


def archived():
    rows={}
    for f in (FIELD/"admission_live.csv",FIELD/"confirm_live.csv",OUT/"fresh.csv"):
        for r in read(f):
            if r["arm"] in ("b_only",selected()):
                key=(r["name"],r["arm"],int(r["seed"]))
                assert key not in rows
                rows[key]=r
    assert len(rows)==2*len(EVAL)*len(SEEDS)
    return rows


def recover(r):
    job=json.loads((ROOT/r["run"]/"complete.json").read_text())
    assert all(online.digest(Path(f))==v for f,v in job["sha256"].items())
    assert job["arm"]==r["arm"]
    row=online.run(job,Path(r["run"]).parts[2],True)
    assert row["run"]==r["run"] and row["cycles"]==float(r["cycles"])
    row.update(name=r["name"],seed=int(r["seed"]),train_input=0)
    return row


def runs(n,arms,controls,no_pf):
    ref=load(f"micro_{n}__o0")
    ident=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    base={r["arm"]:r for r in read(TRACES/n/"baselines.csv")}
    fast=live(base["fast"],ident)
    rows=[]
    for seed in SEEDS:
        group={}
        for a in ["b_only",selected(),*arms]:
            row=(recover(controls[n,a,seed]) if a in ("b_only",selected()) else one((n,a,seed),True))
            assert row["arm"]==a and row["roi_insts"]>=2000000
            job=json.loads((ROOT/row["run"]/"complete.json").read_text())
            config=Path(job["args"][job["args"].index("--neural-config")+1])
            assert config.read_text().splitlines()[0]==installed(seed,"b_only").read_text().splitlines()[0]
            row["model_sha256"]=online.digest(config)
            group[a]=(row,*checked(row,ref,ident))
        b,bt,bp=group["b_only"]
        old,ot,op=group[selected()]
        if seed==SEEDS[0]:
            assert float(base["b_only"]["cycles"])==b["cycles"]
            assert np.array_equal(live(base["b_only"],ident),bt)
            test=one((n,CONTROL,seed),True)
            assert test["cycles"]==old["cycles"]
            assert all(np.array_equal(x,y) for x,y in zip(checked(test,ref,ident),(ot,op)))
        residual=ref.miss & np.isin(fast,[1,2]) & (bt!=0)
        bs,bv=service(b)
        for a,(r,t,p) in group.items():
            x=report(r,b,t,bt,ref.miss,p,bp)
            s,v=service(r)
            still=residual & bv & v & np.isin(bt,[1,2]) & np.isin(t,[1,2])
            rescued=residual & (t==0)
            x.update(ipc_vs_fast_pct=100*(float(base["fast"]["cycles"])/r["cycles"]-1),
                     ipc_vs_nopf_pct=100*(no_pf[n]/r["cycles"]-1),
                     ipc_vs_old_pct=100*(old["cycles"]/r["cycles"]-1),
                     cycles_vs_old=old["cycles"]-r["cycles"],
                     pending_vs_old=int(op.sum())-int(p.sum()),
                     old_gained=int((ref.miss & (ot!=0) & (t==0)).sum()),
                     old_lost=int((ref.miss & (ot==0) & (t!=0)).sum()),
                     fast_b_residual=int(residual.sum()),residual_timely=int(rescued.sum()),
                     residual_still_gap=int(still.sum()),
                     still_earlier=int(np.sum(still & (s<bs))),
                     still_later=int(np.sum(still & (s>bs))),
                     still_service_saved=int(np.sum(bs[still]-s[still])),
                     still_pending_saved=int(bp[still].sum())-int(p[still].sum()),
                     rescued_pending_saved=int(bp[rescued].sum())-int(p[rescued].sum()),
                     residual_pending_saved=int(bp[residual].sum())-int(p[residual].sum()),
                     verify_run=test["run"] if seed==SEEDS[0] and a==selected() else "")
            x["old_net"]=x["old_gained"]-x["old_lost"]
            x["dram_vs_old_pct"]=(100*(r["dram_bytes_per_ki"]/old["dram_bytes_per_ki"]-1)
                                   if old["dram_bytes_per_ki"] else "")
            x["local_use_pct"]=(100*x["learned_use_local"]/x["learned_local_sent"]
                                if x["learned_local_sent"] else "")
            for k in ("inflight present duplicates xlat_faults probe_busy expired learned_memo_hits "
                      "learned_hop_2 learned_hop_3 learned_hop_4 learned_hop_5 learned_macs "
                      "learned_path_retained learned_path_updates learned_path_overflow "
                      "learned_path_considered learned_relay_queries learned_relay_grants "
                      "learned_relay_proposals learned_relay_miss_drops learned_relay_continued "
                      "learned_relay_full learned_relay_merged learned_relay_seed").split():
                x[k]=r.get(k,0)
            if a in arms:
                assert sum(x[f"learned_hop_{i}"] for i in range(2,6))==x["learned_jump_proposed"]
            rows.append(x)
    print(n,len(rows),"checked",flush=True)
    return rows


def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["name"],r["arm"]),[]).append(r)
    out=[]
    for (n,a),group in groups.items():
        assert len(group)==len(SEEDS) and {r["seed"] for r in group}==set(SEEDS)
        d=dict(name=n,arm=a,wins_old=sum(r["cycles_vs_old"]>0 for r in group),
               losses_old=sum(r["cycles_vs_old"]<0 for r in group))
        for k in group[0]:
            if k in ("name","arm","window","seed","train_input","run","model_sha256","verify_run"):
                continue
            vals=[float(r[k]) for r in group if r[k]!=""]
            d[k]=mean(vals) if vals else ""
            if k in ("ipc_vs_b_pct","ipc_vs_old_pct","ipc_vs_fast_pct","net","old_net",
                     "dram_vs_b_pct","dram_vs_old_pct","learned_local_sent"):
                d[k+"_sd"]=stdev(vals) if len(vals)>1 else ""
        out.append(d)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--names",nargs="+",default=EVAL)
    p.add_argument("--prefix",default="")
    args=p.parse_args()
    setup()
    controls=archived()
    nopf={r["name"]:float(r["nopf_cycles"]) for f in (OLD.parent/"temporal/inputs.csv",
          OLD/"fresh_inputs.csv",FIELD/"inputs.csv",FIELD/"confirm_input.csv",OUT/"inputs.csv")
          for r in read(f)}
    with ThreadPoolExecutor(args.jobs) as pool:
        rows=[row for group in pool.map(lambda n:runs(n,args.arms,controls,nopf),args.names)
              for row in group]
    online.write(OUT/(args.prefix+"live.csv"),rows)
    online.write(OUT/(args.prefix+"effects.csv"),summary(rows))
