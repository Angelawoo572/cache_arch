"""Collect matched IPC effects without pooling fits or confusing denominators."""
from statistics import mean, stdev, geometric_mean
from query_runs import SEEDS, OUT, read, online
from qfield import FAMILIES

NAMES=("key_new4","key_new2","radix4","radix_base")
ARMS=["q_"+k for k in FAMILIES]+["q_lead","q_unique","reuse_cross","reuse_mlp"]


def table(prefix):
    return {(r["name"],r["arm"],int(r["seed"])):r for r in read(OUT/(prefix+"live.csv"))}


def merge():
    results={}
    for prefix in ("transfer_","lead_","unique_","reuse_",""):
        for key,r in table(prefix).items():
            if key in results:
                assert r["run"]==results[key]["run"]
            elif key[0] in NAMES:
                results[key]=r
    return results


def verify_memo():
    early=table("train_")
    memo=table("bits_train_")
    for name in ("key_train2","key_train4"):
        a=early[name,"geom_wide",SEEDS[0]]
        b=memo[name,"q_cross",SEEDS[0]]
        for k in ("cycles","timely","rob_pending","learned_macs","issued","accuracy",
                  "learned_query_keys","learned_query_nodes"):
            assert a[k]==b[k],(name,k,a[k],b[k])


def field_errors():
    """Keep the offline choice counts separate from live scheduling statistics."""
    history=read(OUT/"association.csv")
    cost={r["kind"]:r for r in read(OUT/"hardware.csv")}
    live=table("transfer_")
    groups={r["arm"]:r for r in read(OUT/"transfer_groups.csv")}
    results=[]
    for family in FAMILIES:
        arm="q_"+family
        replay=[r for r in history if r["kind"]==family and r["name"] in NAMES
                and r["random_key"]=="0"]
        assert {(r["name"],int(r["seed"])) for r in replay}=={
            (n,s) for n in NAMES for s in SEEDS}
        d=dict(arm=arm)
        for k in ("links","scored","present","correct","complete","exact"):
            d["replay_"+k]=sum(int(r[k]) for r in replay)
        d.update(replay_missing=d["replay_scored"]-d["replay_present"],
                 replay_wrong=d["replay_present"]-d["replay_correct"],
                 replay_field_pct=100*d["replay_correct"]/d["replay_scored"],
                 four_cycles=cost[family]["four_cycles"],four_macs=cost[family]["four_macs"],
                 ipc_vs_old_pct=groups[arm]["ipc_vs_old_pct"])
        batch=[live[n,arm,s] for n in NAMES for s in SEEDS]
        for k in ("learned_query_nodes","learned_query_scored","learned_query_busy",
                  "learned_query_full","learned_mac_wait","old_gained","old_lost",
                  "old_net","cycles_vs_old","pending_vs_old"):
            d["live_"+k]=sum(float(r.get(k) or 0) for r in batch)/len(SEEDS)
        results.append(d)
    assert len({r["replay_scored"] for r in results})==1
    online.write(OUT/"field_errors.csv",results)


def summary():
    verify_memo()
    field_errors()
    data=merge()
    out=[]
    for arm in ARMS:
        for group,names in [("four",NAMES),("new",NAMES[:2]),("earlier",NAMES[2:])]:
            d=dict(arm=arm,group=group,names=len(names),fits=len(SEEDS))
            sample=[data[n,arm,s] for n in names for s in SEEDS]
            for base in ("fast","b_only","old","q_cross","q_mlp","q_lead"):
                def ratio(n,s):
                    control=data[n,base,0 if base=="fast" else s]
                    return float(control["cycles"])/float(data[n,arm,s]["cycles"])
                paired=[geometric_mean(ratio(n,s) for n in names) for s in SEEDS]
                d["ipc_ratio_"+base]=geometric_mean(paired)
                d["ipc_"+base+"_sd_pp"]=100*stdev(paired)
                d["wins_"+base]=sum(ratio(n,s)>1 for n in names for s in SEEDS)
            def total(k):
                return sum(float(r.get(k) or 0) for r in sample)
            d.update(accuracy=100*total("useful")/total("issued"),
                     timeliness=100*total("useful")/(total("useful")+total("late_issues")),
                     coverage=100*total("timely")/total("original_misses"),
                     residual_pct=100*total("new_residual_timely")/total("fast_b_old_residual"),
                     macs_per_load=total("learned_macs")/total("load_commits"),
                     dram_vs_old_pct=mean(float(r["dram_vs_old_pct"]) for r in sample))
            for k in ("old_gained","old_lost","old_net","cycles_vs_old","pending_vs_old",
                      "fast_b_old_residual","new_residual_timely","learned_query_keys",
                      "learned_query_nodes","learned_query_busy","learned_query_full",
                      "learned_query_reused","learned_query_scored","learned_query_field_macs",
                      "learned_query_gate_macs","learned_query_shortcut","learned_query_update_full",
                      "issue_full","xlat_misses","learned_mac_wait"):
                d[k]=total(k)/len(SEEDS)
            out.append(d)
    online.write(OUT/"paired.csv",out)
    per_fit=[]
    for s in SEEDS:
        for arm in ARMS:
            for n in NAMES:
                r=data[n,arm,s]
                d=dict(arm=arm,name=n,seed=s)
                for k in ("ipc_vs_old_pct","cycles","rob_pending","old_net","macs_per_load",
                          "learned_query_reused","learned_query_scored","learned_query_eligible",
                          "learned_query_full","learned_query_busy","learned_query_keys",
                          "learned_query_skip",*("learned_query_lead_"+str(j) for j in (0,1,2,4,8,16))):
                    d[k]=float(r.get(k) or 0)
                per_fit.append(d)
    online.write(OUT/"lead_by_fit.csv",per_fit)


if __name__=="__main__":
    summary()
