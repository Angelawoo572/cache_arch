"""Early prefix screening and matched full gem5 measurements of comparison A."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from itertools import product
from statistics import geometric_mean, mean
from bst_capture import OUT,RAW,ROOT,TREES,SEEDS,online,setup
from query_runs import build as original, publish, read, length, OUT as QUERY
from pathlib import Path

DEPTHS=(0,1,2,4,8,16)


def reference(name,seed):
    job=original(name,"q_joint",seed)
    return Path(job["args"][job["args"].index("--neural-config")+1]).read_text()


def run(name,seed,arm,plan,short=False,summary=False):
    window="micro_"+name+"__o0"
    warm,measure=length(window)
    folder=RAW/"plans"/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    config=reference(name,seed)
    if plan:
        size,depth,slots,minimum,source=plan
        net=(OUT/"models"/str(seed)/f"b{size}.txt").relative_to(ROOT) if size else "-"
        config+=f"compareA {net} {size} {depth} {slots} {minimum} {source}\n"
    image=folder/(arm+".txt")
    publish(image,config)
    job=online.request(window,arm,warm,measure//2 if short else measure,folder)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    assert job["sha256"][str(image)]==online.digest(image)
    if plan and size:
        assert job["sha256"][str(ROOT/net)]==online.digest(ROOT/net)
    row=online.run(job,"compare_prefix" if short else "compare_live",summary)
    row.update(name=name,seed=seed,model_sha256=job["sha256"][str(image)])
    return row


def execute(tasks,jobs):
    result={}
    with ThreadPoolExecutor(jobs) as pool:
        futures={pool.submit(run,*t):t[:3] for t in tasks}
        for i,f in enumerate(as_completed(futures),1):
            key=futures[f]
            r=f.result()
            print(i,"/",len(tasks),*key,int(r["cycles"]),"cycles",
                  {k[12:]:v for k,v in r.items() if k.startswith("learned_cmp_") and v},flush=True)
            result[key]=r
    return result


def geometry():
    rows={int(r["rows"]) for r in read(OUT/"selected.csv") if int(r["global_chosen"])}
    size,=rows
    return size


def screen(jobs):
    size=geometry()
    # A wide range of continuation lengths at the replay-selected capacity.
    # Also test a cold root, less parallel state, and longer confirmation.
    variants={"off":None,"from_root":(0,max(DEPTHS),4,1,0)}
    for d in DEPTHS:
        variants["extra"+str(d)]=(size,d,4,1,0)
    for n in sorted({int(r["rows"]) for r in read(OUT/"selected.csv")}):
        if n!=size:
            variants["capacity"+str(n)]=(n,4,4,1,0)
    variants["one_slot"]=(size,4,1,1,0)
    variants["eight_slots"]=(size,4,8,1,0)
    variants["support"]=(size,4,4,8,0)
    tasks=[("tree",s,a,variants[a],True) for s,a in product(SEEDS,variants)]
    data=execute(tasks,jobs)
    screen_rows=[]
    for arm,plan in variants.items():
        points=[data["tree",s,arm] for s in SEEDS]
        ratios=[data["tree",s,"off"]["cycles"]/v["cycles"] for v,s in zip(points,SEEDS)]
        size,d,w,m,src=plan or (0,0,0,0,0)
        item=dict(arm=arm,rows=size,depth=d,slots=w,minimum=m,source=src,
                  ipc_pct=100*(geometric_mean(ratios)-1),wins=sum(v>1 for v in ratios))
        for seed,r,ratio in zip(SEEDS,points,ratios):
            item[f"cycles_{seed}"]=r["cycles"]
            item[f"ratio_{seed}"]=ratio
            item[f"run_{seed}"]=r["run"]
        for k in ("learned_cmp_edges","learned_cmp_register","learned_cmp_load",
                  "learned_cmp_register_hits","learned_cmp_load_hits","learned_cmp_scored",
                  "learned_cmp_busy","learned_cmp_full","learned_cmp_nodes","learned_cmp_next",
                  "learned_cmp_terminal","learned_cmp_macs","dram_bytes_per_ki","rob_pending"):
            item[k]=mean(r.get(k,0) for r in points)
        screen_rows.append(item)
    win=max((r for r in screen_rows if r["rows"]),key=lambda r:(r["ipc_pct"],-r["rows"],-r["slots"],-r["depth"]))
    for r in screen_rows:r["chosen"]=int(r==win)
    online.write(OUT/"screen.csv",screen_rows)
    print("Selected",win["arm"],win["ipc_pct"],flush=True)


def choices():
    r,=[r for r in read(OUT/"screen.csv") if int(r["chosen"])]
    shape=tuple(int(r[k]) for k in ("rows","depth","slots","minimum"))
    return {"cmp_all":shape+(0,), "cmp_register":shape+(1,), "cmp_memory":shape+(2,)}


if __name__=="__main__":
    setup()
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("screen","live","check","transfer"))
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--arms",nargs="+")
    o=parser.parse_args()
    if o.mode=="screen":
        screen(o.jobs)
    elif o.mode=="check":
        execute([(n,SEEDS[0],"cmp_off",None) for n in TREES],o.jobs)
    elif o.mode=="transfer":
        from query_inputs import TEST
        # Use the same image on every input. The four tree runs already exist.
        cfg=choices()["cmp_all"]
        execute([(n,s,"cmp_all",cfg) for n,s in product(TEST,SEEDS) if n not in TREES],o.jobs)
    else:
        configs=choices()
        tasks=[(n,s,a,configs[a]) for a,s,n in product(o.arms or configs,SEEDS,TREES)]
        execute(tasks,o.jobs)
