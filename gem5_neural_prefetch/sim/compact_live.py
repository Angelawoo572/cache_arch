"""Compact comparisons use only the original BST for selection.

All arms share retired operands, the field MLP, all B descriptors, the
translator and the L2 issuer. The three rankers see identical directory
rules. Timing, reservations and the resulting execution are live.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from statistics import geometric_mean, mean, stdev
from bst_capture import ROOT, SEEDS, TREES, online, setup
from query_runs import OUT as QUERY, read, publish, previous, length, TEST

RAW = ROOT/"raw/brain/compact"
OUT = ROOT/"measurement/brain/compact"
METHODS = ("mlp","cross","cross2")
PRIOR = OUT.parent/"compare"


def basetext(seed,gate):
    text = previous(seed).read_text().rstrip()
    plan = (QUERY/f"plans/{seed}/q_joint.txt").read_text().split()
    if gate != "unique":
        plan[2] = f"measurement/brain/lead_probe/models/{seed}/{gate}.txt"
        plan[-1] = "-2"
    return text+"\n"+" ".join(plan)+"\n"


def plan(seed,arm,kind,b,k,p,gate="unique"):
    text = basetext(seed,gate)
    prior, = [r for r in read(PRIOR/"screen.csv") if int(r["chosen"])]
    if kind in METHODS:
        net = OUT/f"models/{seed}/{kind}.txt"
        text += (f"compactA {net.relative_to(ROOT)} {b} {k} {p} "
                 f"{prior['depth']} {prior['slots']} {prior['minimum']}\n")
    elif kind == "legacy":
        net = PRIOR/f"models/{seed}/b{prior['rows']}.txt"
        text += (f"compareA {net.relative_to(ROOT)} {prior['rows']} "
                 f"{prior['depth']} {prior['slots']} {prior['minimum']} 0\n")
    else:
        assert kind == "off"
    dest = RAW/f"plans/{seed}/{arm}.txt"
    dest.parent.mkdir(exist_ok=True,parents=True)
    publish(dest,text)
    return dest


def run(name,seed,arm,short=False,summary=False):
    window=f"micro_{name}__o0"
    warm,measure=length(window)
    path=RAW/f"plans/{seed}/{arm}.txt"
    job=online.request(window,arm,warm,measure//2 if short else measure,path.parent)
    job["args"]+=["--ml-dest","L2"]
    job.update(outcomes="head_wait_and_private",rob_and_fills=True,log_codec="zstd",hold="observe")
    sha=job["sha256"][str(path)]
    assert sha==online.digest(path)
    row=online.run(job,"compact_train" if short else "compact_live",summary)
    row.update(name=name,seed=seed,model_sha256=sha)
    return row


def execute(tasks,jobs,short=False):
    data={}
    with ThreadPoolExecutor(jobs) as pool:
        future={pool.submit(run,*t,short):t for t in tasks}
        for j,f in enumerate(as_completed(future),1):
            t=future[f]
            r=f.result()
            data[t]=r
            print(j,"/",len(future),*t,int(r["cycles"]),"cycles",
                  r.get("learned_cmp_scored",0),"selections",flush=True)
    return data


def geometry(r):
    return tuple(int(r[x]) for x in ("bits","banks","precision"))


def variants():
    rows=read(OUT/"geometry.csv")
    shapes={geometry(r) for r in rows if int(r["budget"])}
    # Retain a second frontier by mean depth conditional on a hit. This
    # checks whether fewer, deeper jumps can offset missed opportunities.
    for cap in (8192,16384,24576):
        pool=[r for r in rows if int(r["bytes"])<=cap and int(r["multi"])]
        deep=max(pool,key=lambda r:int(r["deepest"])/int(r["hit"]))
        shapes.add(geometry(deep))
    variants={"off":("off",0,0,0),"legacy":("legacy",0,0,0)}
    for b,k,p in sorted(shapes):
        for kind in METHODS:
            variants[f"{kind}_{b}_{k}_{p}"]=(kind,b,k,p)
    return variants


def counter(row,k):
    return row.get("learned_cmp_"+k,0)


def stats(r):
    d={k:counter(r,k) for k in ("register load register_hits load_hits busy full "
       "edges writes write_drops scored rank_latency rank_wait macs depth max_depth "
       "nodes next selected terminal offers_0 offers_1 offers_2 offers_3 offers_4").split()}
    d["hits"]=d["register_hits"]+d["load_hits"]
    for i in range(32):
        d["depth_"+str(i)]=counter(r,"depth_"+str(i))
    d["depth_ge_21"]=sum(d["depth_"+str(i)] for i in range(21,32))
    return {"dir_"+k:v for k,v in d.items()}


def screen(jobs):
    choices=variants()
    for arm,layout in choices.items():
        for seed in SEEDS:
            plan(seed,arm,*layout)
    tasks=[("tree",s,a) for s,a in product(SEEDS,choices)]
    data=execute(tasks,jobs,True)
    ref={r["arm"]:r for r in read(PRIOR/"screen.csv")}
    for name,old in [("off","off"),("legacy","extra16")]:
        for seed in SEEDS:
            assert data["tree",seed,name]["cycles"]==float(ref[old]["cycles_"+str(seed)])
    rows=[]
    for arm,(kind,b,k,p) in choices.items():
        for s in SEEDS:
            r=data["tree",s,arm]
            row=dict(arm=arm,kind=kind,seed=s,bits=b,banks=k,precision=p,
                     bytes=32768 if kind=="legacy" else 8*(2**k-1)*(2**b))
            for key in ("cycles","ipc","roi_insts","run","model_sha256","rob_pending",
                        "learned_macs","dram_bytes_per_ki","issue_full","xlat_misses"):
                row[key]=r[key]
            row.update(stats(r))
            for control in ("off","legacy"):
                row["vs_"+control]=data["tree",s,control]["cycles"]/r["cycles"]
            rows.append(row)
    online.write(OUT/"screen_live.csv",rows)
    scored=[]
    for a,layout in choices.items():
        group=[r for r in rows if r["arm"]==a]
        row={k:group[0][k] for k in ("arm","kind","bits","banks","precision","bytes")}
        for base in ("off","legacy"):
            ratios=[r["vs_"+base] for r in group]
            row["ipc_vs_"+base+"_pct"]=100*(geometric_mean(ratios)-1)
            row["sd_vs_"+base+"_pp"]=100*stdev(ratios)
            row["wins_"+base]=sum(x>1 for x in ratios)
        for key in ("dir_depth","dir_depth_ge_21","dir_max_depth","dir_hits","dir_scored",
                    "dir_writes","dir_macs","dir_busy","dir_write_drops","dir_rank_wait",
                    "learned_macs","rob_pending","dram_bytes_per_ki"):
            row[key]=mean(r[key] for r in group)
        hits=row["dir_hits"]
        row["mean_depth"]=row["dir_depth"]/hits if hits and layout[0] in METHODS else ""
        scored.append(row)
    # Use a common layout in the three-family evaluation. The geometric
    # mean over families prevents choosing a table for a single lucky seed.
    scores={}
    for r in scored:
        if r["kind"] in METHODS:
            scores.setdefault(geometry(r),[]).append(1+r["ipc_vs_legacy_pct"]/100)
    best=max(scores,key=lambda x:(geometric_mean(scores[x]),-8*(2**x[1]-1)*2**x[0]))
    pool=[r for r in scored if geometry(r)==best]
    chosen=max(pool,key=lambda r:(r["ipc_vs_legacy_pct"],-r["dir_macs"]))
    for r in scored:
        r["layout"]=int(geometry(r)==best)
        r["chosen"]=int(r["arm"]==chosen["arm"])
    online.write(OUT/"screen.csv",scored)
    print("Selected",chosen,flush=True)


def selected():
    winner,=[r for r in read(OUT/"screen.csv") if int(r["chosen"])]
    return winner["kind"],geometry(winner)


def publish_plans(gate):
    kind,shape=selected()
    manifest=[]
    for seed in SEEDS:
        for k in METHODS:
            arm="winner" if k==kind else "rank_"+k
            path=plan(seed,arm,k,*shape,gate=gate)
            manifest.append(dict(seed=seed,arm=arm,kind=k,gate=gate,
                                 bits=shape[0],banks=shape[1],precision=shape[2],
                                 sha256=online.digest(path),text=path.read_text().rstrip().replace("\n"," | ")))
    online.write(OUT/"plans.csv",manifest)


if __name__=="__main__":
    setup()
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("screen","plan","trees","transfer"))
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--gate",default="unique")
    parser.add_argument("--names",nargs="+",choices=TEST)
    args=parser.parse_args()
    if args.mode=="screen":
        screen(args.jobs)
    elif args.mode=="plan":
        publish_plans(args.gate)
    elif args.mode=="trees":
        arms=sorted({r["arm"] for r in read(OUT/"plans.csv")})
        execute(list(product(TREES,SEEDS,arms)),args.jobs)
    else:
        # Launch long, serial walks first.
        durations={r["name"]:float(r["cycles"]) for r in read(QUERY/"joint_live.csv")
                   if r["arm"]=="fast"}
        names=args.names or [n for n in TEST if n not in TREES]
        order=sorted(names,key=lambda n:-durations[n])
        execute(list(product(order,SEEDS,["winner"])),args.jobs)
