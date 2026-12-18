"""Rerun the four-way evaluation trie after the development priority sweep.

Use identical thresholds for active walks across all encoders. The earlier
focus comparison remains separate and supplied the motivation for this test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, mean, stdev

from batch_slots import paced
from tline_live import COMPACT, RAW, OUT, SEEDS, MODELS, WINDOWS, selected
from tline_live import online, write, read, length, setup
from tline_priority import read_priority, choice
from tline_results import load_run, verify_pair


def execute(seed,kind,t):
    n="radix4"
    if kind==selected():
        return read_priority(n,seed,kind)
    src=RAW/f"plans/{seed}/{kind}.txt"
    r,=[x for x in read(OUT/"plans.csv") if int(x["seed"])==seed and x["kind"]==kind]
    assert online.digest(src)==r["sha256"]
    cfg=RAW/f"priority/{t}/{seed}/{kind}.txt"
    cfg.write_text(src.read_text()+f"walkPriority {t}\n")
    window=WINDOWS[n]
    job=online.request(window,kind,*length(window),cfg.parent)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    row=online.run(job,"timeline_priority")
    row.update(model_sha256=job["sha256"][str(cfg)],seed=seed,name=n)
    return row


def main(jobs):
    setup()
    t=choice()
    tasks=list(product(SEEDS,MODELS,[t]))
    runs={}
    with ThreadPoolExecutor(jobs) as pool:
        for i,(key,r) in enumerate(paced(pool,execute,tasks,jobs),1):
            runs[key[:2]]=r
            print(i,len(tasks),*key,r["cycles"],flush=True)
    prior={int(r["seed"]):r for r in read(COMPACT/"live.csv") if r["name"]=="radix4"}
    old={(int(r["seed"]),r["arm"]):r for r in read(OUT/"focus_live.csv") if r["name"]=="radix4"}
    rows=[]
    summary=[]
    for k in MODELS:
        for s in SEEDS:
            before=old[s,k]
            after=runs[s,k]
            raw,manifest=load_run(before["run"])
            assert raw["cycles"]==float(before["cycles"])
            assert raw["load_commits"]==after["load_commits"]
            md=verify_pair(before,manifest,after)
            item=dict(kind=k,seed=s,threshold=t,prior=float(prior[s]["cycles"]),manifest=md,
                      model=after["model_sha256"],run=after["run"])
            for version,system in (("initial",raw),("priority",after)):
                item[version+"_cycles"]=system["cycles"]
                item[version+"_ratio"]=item["prior"]/system["cycles"]
                for m in ("tl_grants","tl_updates","tl_deferred","mac_wait","mac_drops",
                          "query_nodes","query_busy"):
                    item[version+"_"+m]=system.get("learned_"+m,0)
            rows.append(item)
        batch=[r for r in rows if r["kind"]==k]
        record=dict(kind=k,threshold=t)
        for version in ("initial","priority"):
            ratios=[r[version+"_ratio"] for r in batch]
            record[version+"_pct"]=100*(geometric_mean(ratios)-1)
            record[version+"_sd_pp"]=100*stdev(ratios)
            for m in ("tl_grants","tl_updates","tl_deferred","mac_wait","mac_drops",
                      "query_nodes","query_busy"):
                record[version+"_"+m]=mean(r[version+"_"+m] for r in batch)
        summary.append(record)
    write(OUT/"radix_trials.csv",rows)
    write(OUT/"radix_priority.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=32)
    main(p.parse_args().jobs)
