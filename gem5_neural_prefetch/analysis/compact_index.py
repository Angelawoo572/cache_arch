"""One small IPC table with training-only inputs explicitly separated."""
from math import isclose
from statistics import geometric_mean, stdev

from compact_plots import sections
from compact_live import OUT, SEEDS, online, read


def main():
    groups, labels = sections()
    training = {"walk_train":"Repeated list", "bucket_train":"Chained hash",
                "branch_train":"Search tree", "key_train4":"4-way keys",
                "key_train2":"2-way keys"}
    extra = OUT.parent/"compact_extra"
    all_runs = read(OUT/"live.csv")+read(extra/"live.csv")+read(OUT/"training_live.csv")
    assert len(all_runs)==len({r["run"] for r in all_runs})==200
    plans={int(r["seed"]):r["sha256"] for r in read(OUT/"plans.csv") if r["arm"]=="winner"}
    assert all(r["arm"]=="winner" and r["model_sha256"]==plans[int(r["seed"])] for r in all_runs)
    reported={r["group"]:r for r in read(OUT/"windows.csv")+read(OUT/"training.csv")}
    order=[(n,group) for group,names in groups for n in names]
    order.extend((n,"Training") for n in training)
    labels.update(training)
    assert len(order)==len(reported)==40
    rows=[]
    for n,group in order:
        batch=sorted((r for r in all_runs if r["name"]==n),key=lambda r:int(r["seed"]))
        assert [int(r["seed"]) for r in batch]==list(SEEDS)
        for k in ("nopf_ipc","fast_ipc","roi_insts","window","same_values"):
            assert len({r[k] for r in batch})==1
        for r in batch:
            assert isclose(float(r["cycles"])*float(r["ipc"]),float(r["roi_insts"]))
            assert int(r["net"])==int(r["gained"])-int(r["lost"])
        row=reported[n]
        stage=("training only" if n in training else
               ("evaluation / original development tree" if n=="tree" else "evaluation"))
        p=dict(set=stage,family=group,input=n,description=labels[n].rstrip(" *†"),
               window=batch[0]["window"],instructions=batch[0]["roi_insts"],
               control_values_match=batch[0]["same_values"])
        for field in ("nopf_ipc","fast_ipc","ipc"):
            val=geometric_mean(float(r[field]) for r in batch)
            assert isclose(val,float(row[field]))
            p[field]=val
        p["fast_vs_nopf_pct"]=100*(p["fast_ipc"]/p["nopf_ipc"]-1)
        for base in ("fast","nopf"):
            ratios=[float(r["ipc"])/float(r[base+"_ipc"]) for r in batch]
            change=100*(geometric_mean(ratios)-1)
            assert isclose(change,float(row["ipc_vs_"+base+"_pct"]),abs_tol=1e-8)
            p["full_vs_"+base+"_pct"]=change
            p["fit_sd_vs_"+base+"_pp"]=100*stdev(ratios)
        for r in batch:
            p["ipc_seed_"+r["seed"]]=r["ipc"]
        rows.append(p)
    online.write(OUT/"ipc.csv",rows)
    results=[]
    for title,subset in [("evaluation",rows[:35]),("training_only",rows[35:]),
                         ("including_training",rows)]:
        pooled=dict(group=title,inputs=len(subset),runs=len(subset)*len(SEEDS))
        for field in ("nopf_ipc","fast_ipc","ipc"):
            pooled[field]=geometric_mean(r[field] for r in subset)
        for base in ("fast","nopf"):
            pooled["full_vs_"+base+"_pct"]=100*(pooled["ipc"]/pooled[base+"_ipc"]-1)
        results.append(pooled)
    for ref,group in [(read(OUT/"summary.csv"),"all"),(read(extra/"summary.csv"),"all_extra")]:
        entry,=[r for r in ref if r["group"]==group]
        sample=rows[:35] if group=="all" else [r for r in rows if r["family"] in ("Graph","Numerical","Regular") and r["input"]!="stride"]
        for b in ("fast","nopf"):
            pct=100*(geometric_mean(x["ipc"]/x[b+"_ipc"] for x in sample)-1)
            assert isclose(pct,float(entry["ipc_vs_"+b+"_pct"]),abs_tol=1e-8)
    online.write(OUT/"ipc_sets.csv",results)
    print("Verified 200 full runs and five model images over 40 inputs.")


if __name__=="__main__":
    main()
