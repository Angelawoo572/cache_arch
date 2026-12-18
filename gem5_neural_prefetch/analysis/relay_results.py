"""Compare A policies on the same checkpoint, B image and load identities."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

import numpy as np
import online_runs as online
from brain_overlap import live
from group_trials import read
from path_data import EVAL
from path_inputs import OUT as OLD
from relay_trials import TRACES, TEST, OUT, STATS, SEEDS, chosen, one, setup
from relay_admission import EXTRA, evaluate, selected
from temporal_live import checked, report
from transfer_links import load
from temporal_trials import ROOT
from trace_io import read_trace


def previous(n,arm,s):
    # Read the original manifest, including executable timestamps and all
    # weights. Older controls may be reused only after matching the new build.
    import json
    rows=read(OLD/"live.csv")
    old,=[r for r in rows if (r["name"],r["arm"],int(r["seed"]))==(n,arm,s)]
    path=ROOT/old["run"]
    job=json.loads((path/"complete.json").read_text())
    assert all(online.digest(Path(f))==v for f,v in job["sha256"].items())
    row=online.run(job,"path_live",True)
    assert row["run"]==old["run"] and float(row["cycles"])==float(old["cycles"])
    row.update(name=n,seed=s)
    return row


def service(row):
    events=read_trace(ROOT/row["run"]/"m5out/hold.bin","<u4").reshape(-1,4)
    assert len(events)==int(row["load_commits"])
    return events[:,0].astype("i8"), (events[:,3]&7)==7


def retained(row):
    # A second build adds optional admission controls. Keep the original
    # comparison rows and verify the unchanged first policy on each input.
    import json
    job=json.loads((ROOT/row["run"]/"complete.json").read_text())
    assert all(online.digest(Path(f))==v for f,v in job["sha256"].items())
    r=online.run(job,"path_live" if "/path_live/" in row["run"] else "relay_live",True)
    assert r["run"]==row["run"] and r["cycles"]==float(row["cycles"])
    r.update(name=row["name"],seed=int(row["seed"]),train_input=0,model_sha256=row["model_sha256"])
    return r


def compare(name,follow=False,confirm=False):
    ref=load(f"micro_{name}__o0")
    ident=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    fast={v["arm"]:v for v in read(TRACES/name/"baselines.csv")}
    old_input={r["name"]:r for f in (OLD.parent/"temporal/inputs.csv",OLD/"fresh_inputs.csv",
                                     OUT/"inputs.csv") for r in read(f)}
    if confirm:
        case,=read(OUT/"confirm_input.csv")
        assert name==case["name"] and case["policy"]==selected()
        old_input[name]=case
    fast_outcome=live(fast["fast"],ident)
    if follow:
        prior_data={(v["arm"],int(v["seed"])):v for v in read(OUT/"live.csv") if v["name"]==name}
    rows=[]
    new=selected() if follow or confirm else chosen()
    for seed in SEEDS:
        group={}
        if follow and seed==SEEDS[0]:
            a=retained(prior_data[chosen(),seed])
            v=evaluate((name,"both",seed),True)
            assert a["cycles"]==v["cycles"]
            assert all(np.array_equal(i,j) for i,j in zip(checked(a,ref,ident),checked(v,ref,ident)))
        for arm in ("b_only","path_time",new):
            if confirm:
                row=evaluate((name,arm,seed),True)
            elif follow:
                row=(evaluate((name,new,seed),True) if arm==new else retained(prior_data[arm,seed]))
            elif name in EVAL and arm in ("b_only","path_time"):
                original=previous(name,arm,seed)
                if seed==SEEDS[0]:
                    test=one((name,arm,seed),"controls",True)
                    assert test["cycles"]==original["cycles"]
                    both=[checked(r,ref,ident) for r in (test,original)]
                    assert all(np.array_equal(a,b) for a,b in zip(*both))
                    row=test
                else:
                    row=original
            else:
                row=one((name,arm,seed),"live",True)
            group[arm]=(row,*checked(row,ref,ident))
        control,b,p=group["b_only"]
        if seed==SEEDS[0]:
            assert float(fast["b_only"]["cycles"])==control["cycles"]
            assert np.array_equal(live(fast["b_only"],ident),b)
        prior,old,old_pending=group["path_time"]
        residual=ref.miss & np.isin(fast_outcome,[1,2]) & (b!=0)
        control_svc,control_valid=service(control)
        for arm,(row,status,pending) in group.items():
            info=report(row,control,status,b,ref.miss,pending,p)
            svc,valid=service(row)
            matched=residual & valid & control_valid
            rescued=residual & (status==0)
            still=matched & np.isin(b,[1,2]) & np.isin(status,[1,2])
            info.update(fast_b_residual=int(residual.sum()),
                        residual_timely=int(rescued.sum()),
                        residual_still_gap=int(still.sum()),
                        still_earlier=int(np.sum(still & (svc<control_svc))),
                        still_later=int(np.sum(still & (svc>control_svc))),
                        still_service_saved=int(np.sum(control_svc[still]-svc[still])),
                        still_pending_saved=int(p[still].sum())-int(pending[still].sum()),
                        rescued_pending_saved=int(p[rescued].sum())-int(pending[rescued].sum()),
                        residual_pending_saved=int(p[residual].sum())-int(pending[residual].sum()))
            info["ipc_vs_fast_pct"]=100*(float(fast["fast"]["cycles"])/row["cycles"]-1)
            info["ipc_vs_nopf_pct"]=100*(float(old_input[name]["nopf_cycles"])/row["cycles"]-1)
            info["ipc_vs_old_pct"]=100*(prior["cycles"]/row["cycles"]-1)
            info["cycles_vs_old"]=prior["cycles"]-row["cycles"]
            info["pending_vs_old"]=int(old_pending.sum())-int(pending.sum())
            for k in ("inflight","present","duplicates","xlat_faults","probe_busy","expired"):
                info[k]=row.get(k,0)
            for k in STATS+EXTRA:
                if k.startswith("learned_relay"):
                    info[k]=row.get(k,0)
            info["old_gained"]=int(np.sum(ref.miss & (old!=0) & (status==0)))
            info["old_lost"]=int(np.sum(ref.miss & (old==0) & (status!=0)))
            info["old_net"]=info["old_gained"]-info["old_lost"]
            info["local_use_pct"]=(100*info["learned_use_local"]/info["learned_local_sent"]
                                   if info["learned_local_sent"] else "")
            info["dram_vs_old_pct"]=(100*(row["dram_bytes_per_ki"]/prior["dram_bytes_per_ki"]-1)
                                      if prior["dram_bytes_per_ki"] else "")
            if follow:
                first=prior_data[chosen(),seed]
                info["ipc_vs_first_pct"]=100*(float(first["cycles"])/row["cycles"]-1)
                info["verify_run"]=v["run"] if seed==SEEDS[0] and arm==new else ""
            rows.append(info)
    print(name,len(rows),"checked",flush=True)
    return rows


def summarize(rows,follow=False,confirm=False):
    results=[]
    names=[rows[0]["name"]] if confirm else TEST
    for n in names:
        for arm in ("b_only","path_time",selected() if follow or confirm else chosen()):
            group=[r for r in rows if r["name"]==n and r["arm"]==arm]
            assert len(set(r["seed"] for r in group))==len(SEEDS)==len(group)
            r=dict(name=n,arm=arm,wins_old=sum(x["cycles_vs_old"]>0 for x in group),
                   losses_old=sum(x["cycles_vs_old"]<0 for x in group))
            for k in group[0]:
                if k in "name window seed arm train_input run model_sha256 verify_run".split():
                    continue
                vals=[float(x[k]) for x in group if x[k]!=""]
                r[k]=mean(vals) if vals else ""
                if k in ("ipc_vs_b_pct","ipc_vs_old_pct","ipc_vs_fast_pct","net","old_net",
                         "dram_vs_b_pct","dram_vs_old_pct","learned_local_sent"):
                    r[k+"_sd"]=stdev(vals) if len(vals)>1 else ""
            results.append(r)
    prefix="confirm_" if confirm else "admission_" if follow else ""
    online.write(OUT/(prefix+"effects.csv"),results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--follow",action="store_true")
    opt=p.parse_args()
    setup()
    with ThreadPoolExecutor(opt.jobs) as pool:
        rows=[r for batch in pool.map(compare,TEST,[opt.follow]*len(TEST)) for r in batch]
    online.write(OUT/("admission_live.csv" if opt.follow else "live.csv"),rows)
    summarize(rows,opt.follow)
