"""Compare complete executions at identical committed load ordinals."""
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, mean, stdev
from pathlib import Path
import argparse
import json

import numpy as np
from compact_live import (run, stats, selected, setup, read, online, RAW, ROOT, OUT,
                          PRIOR, QUERY, SEEDS, TREES, TEST, METHODS)
from query_runs import captured, previous, installed
from query_results import verify_reference
from retain_results import checked, load, recover, report


def macs(run):
    # Path::reserve creates the total and the per-unit counter together.
    total=run.get("learned_macs",0)
    assert total==sum(run.get("learned_mac_"+k,0) for k in ("a","b","indicator"))
    return total


def paired(name, baseline, archive, plans):
    ref=load("micro_"+name+"__o0")
    ident=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    fast=recover(captured(name)["fast"])
    fast_t,fast_p=checked(fast,ref,ident)
    nominal=archive[name,"fast",0]
    assert fast["cycles"]==float(nominal["cycles"])
    nopf=verify_reference(name,ref)
    assert nopf==float(nominal["nopf_cycles"])
    output=[]
    plans_by_seed={(r["seed"],r["arm"]):r for r in plans}
    for seed in SEEDS:
        legacy=recover(baseline[name,seed])
        old_t,old_p=checked(legacy,ref,ident)
        for arm in sorted({r["arm"] for r in plans} if name in TREES else {"winner"}):
            plan=plans_by_seed[str(seed),arm]
            now=run(name,seed,arm,summary=True)
            assert now["model_sha256"]==plan["sha256"]
            before_job=json.loads((ROOT/legacy["run"]/"complete.json").read_text())
            job=json.loads((ROOT/now["run"]/"complete.json").read_text())
            for k in ("mode","warmup","measure","hold","outcomes","rob_and_fills"):
                assert before_job[k]==job[k],k
            def restored(x):
                return {f:v for f,v in x["inputs"].items() if f!=x["gem5"]}
            assert restored(before_job)==restored(job)
            cfg=Path(job["args"][job["args"].index("--neural-config")+1])
            orig=previous(seed).read_text().splitlines()
            assert orig[0]==installed(seed,"b_only").read_text().strip()
            lines=cfg.read_text().splitlines()
            assert lines[:len(orig)]==orig
            assert lines[len(orig)]==(QUERY/f"plans/{seed}/q_joint.txt").read_text().strip()
            assert all(online.digest(Path(k))==v for k,v in job["sha256"].items())
            t,p=checked(now,ref,ident)
            row=report(now,fast,t,fast_t,ref.miss,p,fast_p)
            for metric in ("ipc","dram"):
                row[metric+"_vs_fast_pct"]=row.pop(metric+"_vs_b_pct")
            for k in ("gained","lost"):
                row[k+"_fast_pending"]=row.pop(k+"_b_pending")
            gains=ref.miss & (old_t!=0) & (t==0)
            losses=ref.miss & (old_t==0) & (t!=0)
            saved=old_p.astype(np.int64)-p.astype(np.int64)
            assert int(saved.sum())==legacy["rob_pending"]-now["rob_pending"]
            row.update(suite="A study",kind=plan["kind"],train_input=int(name=="tree"),
                       gate=plan["gate"],nopf_cycles=nopf,nopf_ipc=now["roi_insts"]/nopf,
                       ipc_vs_nopf_pct=100*(nopf/now["cycles"]-1),fast_cycles=fast["cycles"],
                       fast_ipc=fast["ipc"],fast_dram_bytes_per_ki=fast["dram_bytes_per_ki"],
                       fast_timely=row["reference_timely"],fast_rob_pending=fast["rob_pending"],
                       fast_run=fast["run"],fast_issued=nominal["issued"],
                       fast_used=nominal["useful"],fast_late=nominal["late_issues"],
                       same_values=1,legacy_run=legacy["run"],legacy_cycles=legacy["cycles"],
                       legacy_issued=baseline[name,seed]["issued"],
                       legacy_macs=macs(legacy),legacy_rob_pending=legacy["rob_pending"],
                       legacy_timely=int((ref.miss & (old_t==0)).sum()),
                       legacy_dram=legacy["dram_bytes_per_ki"],legacy_coverage=baseline[name,seed]["coverage"],
                       legacy_net=int(gains.sum())-int(losses.sum()),legacy_gained=int(gains.sum()),
                       legacy_lost=int(losses.sum()),legacy_pending_saved=int(saved.sum()),
                       legacy_neither_saved=int(saved[ref.miss & (old_t!=0) & (t!=0)].sum()),
                       legacy_cycles_saved=legacy["cycles"]-now["cycles"],
                       manifest=online.digest(ROOT/now["run"]/"complete.json"))
            assert row["timely"]-row["legacy_timely"]==row["legacy_net"]
            for variant in ("b_only","q_joint","q_cross","old"):
                row[variant+"_cycles"]=archive[name,variant,seed]["cycles"]
            row["learned_macs"]=macs(now)
            for k in ("xlat_faults","controller_avg_write_queue",
                      "l1d_mshr_blocked_cycles_per_ki","dtb_rdMisses","dtb_rdAccesses"):
                row[k]=now[k]
            row.update(stats(now))
            for k in ("eligible","keys","busy","gate_macs","skip","field_macs",
                      "lead_0","lead_1","lead_2","lead_4","lead_8","lead_16","lead_32","lead_64"):
                row["learned_query_"+k]=now.get("learned_query_"+k,0)
            if row["dir_hits"]:
                assert row["dir_hits"]==sum(row["dir_depth_"+str(i)] for i in range(32))
            output.append(row)
    print(name,len(output),"checked",flush=True)
    return output


def percent(a,b):
    return 100*a/b if b else ""


def aggregate(label, rows):
    names={r["window"] for r in rows}
    assert len(rows)==len(names)*len(SEEDS)
    assert len({(r["window"],r["seed"]) for r in rows})==len(rows)
    def total(k):
        return sum(float(r.get(k) or 0) for r in rows)
    def gm(k):
        return geometric_mean(float(r[k]) for r in rows)
    d=dict(group=label,inputs=len(names),runs=len(rows),ipc=gm("ipc"),
           fast_ipc=gm("fast_ipc"),nopf_ipc=gm("nopf_ipc"))
    for base in ("fast","nopf","legacy","b_only","q_joint","q_cross","old","main"):
        key=base+"_cycles"
        if not all(r.get(key) for r in rows):continue
        ratios=[float(r[key])/float(r["cycles"]) for r in rows]
        fits=[geometric_mean(x for x,r in zip(ratios,rows) if int(r["seed"])==seed)
              for seed in SEEDS]
        d["ipc_vs_"+base+"_pct"]=100*(geometric_mean(fits)-1)
        d["sd_vs_"+base+"_pp"]=100*stdev(fits)
        per_input=[geometric_mean(x for x,r in zip(ratios,rows) if r["window"]==name)
                   for name in names]
        for pop,fn in [("faster",lambda v:v>1),("same",lambda v:v==1),("slower",lambda v:v<1)]:
            d["inputs_"+pop+"_"+base]=sum(fn(v) for v in per_input)
        d["wins_"+base]=sum(x>1 for x in ratios)
        d["ties_"+base]=sum(x==1 for x in ratios)
        d["losses_"+base]=sum(x<1 for x in ratios)
    d.update(accuracy=percent(total("useful"),total("issued")),
             timeliness=percent(total("useful"),total("useful")+total("late_issues")),
             coverage=percent(total("timely"),total("original_misses")),
             fast_accuracy=percent(total("fast_used"),total("fast_issued")),
             fast_timeliness=percent(total("fast_used"),total("fast_used")+total("fast_late")),
             fast_coverage=percent(total("fast_timely"),total("original_misses")),
             macs_per_load=total("learned_macs")/total("load_commits"),
             dram_vs_fast_pct=percent(total("dram_bytes_per_ki")-total("fast_dram_bytes_per_ki"),
                                      total("fast_dram_bytes_per_ki")))
    def traffic(key):
        return sum(float(r[key])*int(r["roi_insts"]) for r in rows)
    d["dram_pooled_vs_fast_pct"]=percent(traffic("dram_bytes_per_ki")-traffic("fast_dram_bytes_per_ki"),
                                         traffic("fast_dram_bytes_per_ki"))
    for k in ("gained lost net issued useful late_issues cycles_saved pending_saved "
              "issue_full jobs_full xlat_misses xlat_faults xlat_rejected original_misses "
              "learned_macs learned_mac_drops learned_mac_wait learned_roots_sent learned_children_sent "
              "learned_query_keys learned_query_busy learned_query_eligible learned_query_skip "
              "learned_query_lead_16 learned_query_lead_32 learned_query_lead_64 "
              "dir_register dir_load dir_hits dir_depth dir_depth_ge_21 dir_offers_0 dir_offers_1 dir_offers_2 dir_offers_3 "
              "dir_offers_4 dir_scored dir_macs dir_writes dir_write_drops dir_nodes dir_busy "
              "dir_full dir_next dir_selected dir_terminal dir_rank_wait dir_rank_latency dir_register_hits dir_load_hits dir_edges").split():
        d[k]=total(k)/len(SEEDS)
    for k in ("l1d_mshr_blocked_cycles_per_ki","l2_mshr_blocked_cycles_per_ki",
              "l3_mshr_blocked_cycles_per_ki","controller_avg_read_queue","controller_avg_write_queue"):
        d[k]=mean(float(r[k]) for r in rows)
    d["mean_depth"]=total("dir_depth")/total("dir_hits") if total("dir_hits") else ""
    d["mean_rank_cycles"]=total("dir_rank_latency")/total("dir_scored") if total("dir_scored") else ""
    if "ipc_vs_legacy_pct" in d:
        for k in ("legacy_net","legacy_gained","legacy_lost","legacy_pending_saved",
                  "legacy_neither_saved","legacy_cycles_saved","legacy_issued"):
            d[k]=total(k)/len(SEEDS)
        d.update(legacy_coverage=percent(total("legacy_timely"),total("original_misses")),
                 legacy_macs_per_load=total("legacy_macs")/total("load_commits"),
                 dram_vs_legacy_pct=percent(total("dram_bytes_per_ki")-total("legacy_dram"),
                                            total("legacy_dram")))
    return d


def tree_table(rows):
    data=[]
    for label,names in [*((n,[n]) for n in TREES),("held_out",TREES[1:]),("trees",TREES)]:
        for kind in METHODS:
            ss=[r for r in rows if r["kind"]==kind and r["name"] in names]
            d=aggregate(label,ss)
            for other in METHODS:
                ref={(r["name"],r["seed"]):float(r["cycles"]) for r in rows if r["kind"]==other}
                ratios=[ref[r["name"],r["seed"]]/float(r["cycles"]) for r in ss]
                d["ipc_vs_"+other+"_pct"]=100*(geometric_mean(ratios)-1)
                d["wins_"+other]=sum(x>1 for x in ratios)
                d["ties_"+other]=sum(x==1 for x in ratios)
            data.append(dict(kind=kind,**d))
    online.write(OUT/"tree_results.csv",data)


def suite(only_trees,jobs):
    baseline={(r["name"],int(r["seed"])):r for r in read(PRIOR/"transfer_live.csv")}
    archive={(r["name"],r["arm"],int(r["seed"])):r for r in read(QUERY/"joint_live.csv")}
    plans=read(OUT/"plans.csv")
    names=TREES if only_trees else TEST
    with ThreadPoolExecutor(jobs) as pool:
        rows=[r for batch in pool.map(lambda n:paired(n,baseline,archive,plans),names) for r in batch]
    trees=[r for n in TREES for r in rows if r["name"]==n]
    online.write(OUT/"tree_live.csv",trees)
    tree_table(trees)
    if only_trees:return
    primary=[r for r in rows if r["arm"]=="winner"]
    online.write(OUT/"live.csv",primary)
    for label in ("all_21","non_tree"):
        batch=[r for r in primary if label=="all_21" or r["name"] not in TREES]
        print(label,len(batch),aggregate(label,batch)["ipc_vs_fast_pct"])


def merge(include_extra):
    plans={int(r["seed"]):r["sha256"] for r in read(OUT/"plans.csv") if r["arm"]=="winner"}
    rows=read(OUT/"live.csv")
    assert len(rows)==105
    if include_extra:
        extra=read(OUT.parent/"compact_extra/live.csv")
        assert len(extra)==70
        for r in extra:
            r.update(stats({k:float(v or 0) for k,v in r.items() if k.startswith("learned_cmp_")}))
        rows.extend(extra)
    assert all(r["arm"]=="winner" and r["model_sha256"]==plans[int(r["seed"])] for r in rows)
    assert len({r["run"] for r in rows})==len(rows)
    assert all(int(r["roi_insts"]) in (2000000,20000000) for r in rows)
    records=[]
    for w in dict.fromkeys(r["window"] for r in rows):
        group=[r for r in rows if r["window"]==w]
        one=group[0]
        assert len(group)==5 and len({r["same_values"] for r in group})==1
        d=aggregate(one["name"],group)
        records.append(dict(window=w,suite=one["suite"],same_values=one["same_values"],
                            roi_insts=one["roi_insts"],**d))
    prefix="" if include_extra else "primary_"
    online.write(OUT/(prefix+"windows.csv"),records)
    groups={"branching":["radix4","radix_base","key_new2","key_new4"],
            "trees":TREES,"evaluation_trees":TREES[1:],
            "indirect":["index2","index1","csr"],
            "repeated":["walk128","walk_test","walk64","walk_small","unseen_walk"],
            "cold":["cold_test","list"],"hash":["bucket_test","hash"],"stride":["stride"],
            "A study":TEST}
    summary=[aggregate(label,[r for r in rows if r["name"] in names])
             for label,names in groups.items()]
    if include_extra:
        summary.append(aggregate("additional_14",[r for r in rows if r["suite"]!="A study"]))
        summary.append(aggregate("outside_branching",[r for r in rows if r["name"] not in groups["branching"]]))
        for tag in ("graph","numerical","regular"):
            summary.append(aggregate(tag,[r for r in rows if r["suite"]==tag]))
        summary.append(aggregate("equal_control_values",[r for r in rows if int(r["same_values"])]))
        summary.append(aggregate("excluding_development_tree",[r for r in rows if r["name"]!="tree"]))
        summary.append(aggregate("all",rows))
    online.write(OUT/(prefix+"summary.csv"),summary)
    for r in summary:
        print(r["group"],r["inputs"],round(r["ipc_vs_fast_pct"],5),round(r["ipc_vs_nopf_pct"],5))


if __name__=="__main__":
    setup()
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("trees","primary","merge"))
    p.add_argument("--jobs",default=3,type=int)
    opt=p.parse_args()
    if opt.mode=="merge":
        merge(True)
    else:
        suite(opt.mode=="trees",opt.jobs)
        if opt.mode=="primary":
            merge(False)
