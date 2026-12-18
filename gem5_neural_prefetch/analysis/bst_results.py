"""Rejoin every retired PC and byte address before scoring the new extension."""
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean, mean, stdev
import numpy as np
from bst_live import run,choices,QUERY,OUT,TREES,SEEDS,online,setup,read
from bst_measure import load as nodes
from retain_results import load, checked, report, recover

STATS=("cmp_edges cmp_register cmp_load cmp_register_hits cmp_load_hits cmp_scored "
       "cmp_busy cmp_full cmp_nodes cmp_next cmp_terminal cmp_macs cmp_selected "
       "macs mac_wait mac_drops").split()


def case(name,archive):
    ref=load("micro_"+name+"__o0")
    ids=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    data=[]
    a,t=nodes(name)
    # These tags are ordinal joins on real committed operands under Fast.
    # Only pivot loads qualify. A separate bin accounts for all other loads.
    kinds=np.full(len(t),2,dtype=np.int8)
    kinds[a["index"]]=a["memory"].astype(np.int8)
    fast=archive[name,"fast",0]
    baseline=choices()
    checks=[]
    for seed in SEEDS:
        prior=archive[name,"q_joint",seed]
        old=recover(prior)
        before,p=checked(old,ref,ids)
        if seed==SEEDS[0]:
            again=run(name,seed,"cmp_off",None,summary=True)
            same,q=checked(again,ref,ids)
            assert np.array_equal(same,before) and np.array_equal(p,q)
            assert again["cycles"]==old["cycles"]
            checks.append(dict(name=name,cycles=again["cycles"],matches=len(p),seed=seed,
                          reference=old["run"],repeat=again["run"]))
        for arm,cfg in baseline.items():
            r=run(name,seed,arm,cfg,summary=True)
            now,q=checked(r,ref,ids)
            d=report(r,old,now,before,ref.miss,q,p)
            for k in ("ipc","dram"):
                orig="ipc_vs_b_pct" if k=="ipc" else "dram_vs_b_pct"
                d[k+"_vs_joint_pct"]=d.pop(orig)
            for k in ("gained","lost"):
                d[k+"_joint_pending"]=d.pop(k+"_b_pending")
            for k in STATS:d[k]=r.get("learned_"+k,0)
            for k in ("l1d_mshr_blocked_cycles_per_ki","xlat_faults","controller_avg_write_queue"):
                d[k]=r[k]
            d.update(joint_cycles=old["cycles"],reference=old["run"],train_input=int(name=="tree"),
                     ipc_vs_fast_pct=100*(float(fast["cycles"])/r["cycles"]-1),
                     ipc_vs_nopf_pct=100*(float(fast["nopf_cycles"])/r["cycles"]-1),
                     joint_rob_pending=old["rob_pending"],joint_mac_per_load=prior["macs_per_load"],
                     joint_coverage=prior["coverage"],joint_accuracy=prior["accuracy"],
                     joint_timeliness=prior["timeliness"])
            for i,label in enumerate(("register","memory","other")):
                group=(kinds==i) & ref.miss
                d[label+"_net"]=int((group & (now==0)).sum())-int((group & (before==0)).sum())
                d[label+"_pending"]=int(p[group].sum())-int(q[group].sum())
            assert sum(d[k+"_net"] for k in ("register","memory","other"))==d["net"]
            data.append(d)
    print(name,len(data),"checked",flush=True)
    return data,checks


def aggregate(data):
    for group,names in [*((n,(n,)) for n in TREES),("held_out",TREES[1:]),("four",TREES)]:
        for arm in choices():
            ss=[d for d in data if d["name"] in names and d["arm"]==arm]
            assert len(ss)==len(names)*len(SEEDS)
            def total(k):return sum(float(x[k]) for x in ss)
            def rate(a,b):return 100*total(a)/total(b) if total(b) else 0
            ratios=[geometric_mean(d["joint_cycles"]/d["cycles"] for d in ss if d["seed"]==s)
                    for s in SEEDS]
            d=dict(group=group,arm=arm,pairs=len(ss),
                ipc_vs_joint_pct=100*(geometric_mean(ratios)-1),sd_pp=100*stdev(ratios),
                wins=sum(r["cycles_saved"]>0 for r in ss),ties=sum(r["cycles_saved"]==0 for r in ss),
                coverage=rate("timely","original_misses"),accuracy=rate("useful","issued"),
                timeliness=100*total("useful")/(total("useful")+total("late_issues")),
                macs_per_load=total("macs")/total("load_commits"))
            for k in ("ipc_vs_fast_pct","ipc_vs_nopf_pct","dram_vs_joint_pct"):
                d[k]=100*(geometric_mean(1+r[k]/100 for r in ss)-1)
            for k in ("gained lost net cycles_saved pending_saved joint_rob_pending register_net "
                      "memory_net other_net register_pending memory_pending other_pending "
                      "xlat_misses xlat_faults issue_full jobs_full issued").split()+STATS:
                d[k]=total(k)/len(SEEDS)
            for k in ("l1d_mshr_blocked_cycles_per_ki","l2_mshr_blocked_cycles_per_ki",
                      "l3_mshr_blocked_cycles_per_ki","controller_avg_read_queue","controller_avg_write_queue"):
                d[k]=mean(r[k] for r in ss)
            yield d


if __name__=="__main__":
    setup()
    archive={(r["name"],r["arm"],int(r["seed"])):r for r in read(QUERY/"joint_live.csv")}
    with ThreadPoolExecutor(4) as pool:
        groups=list(pool.map(lambda name:case(name,archive),TREES))
    data=[d for rows,_ in groups for d in rows]
    online.write(OUT/"rebuild.csv",[r for _,batch in groups for r in batch])
    online.write(OUT/"live.csv",data)
    online.write(OUT/"results.csv",list(aggregate(data)))
