"""Audit unique fixed-work runs and overlap across the published tables."""
from pathlib import Path
import json
from tline_live import ROOT, OUT, read, online, write, WINDOWS, length


def entries():
    for table in ("screen_runs","focus_live","transfer_live","priority_trials","priority_live"):
        for row in read(OUT/(table+".csv")):
            yield table,row["name"],row["run"],float(row["cycles"])
    for row in read(OUT/"weight_runs.csv"):
        for arm in ("weighted","unweighted"):
            yield "weight_"+arm,row["name"],row[arm+"_run"],float(row[arm+"_cycles"])
    for row in read(OUT/"radix_trials.csv"):
        yield "radix_trials","radix4",row["run"],float(row["priority_cycles"])


def audit():
    checked={}
    counts={}
    fingerprints={}
    for table,name,where,cycles in entries():
        folder=ROOT/where
        if where not in checked:
            manifest=folder/"complete.json"
            job=json.loads(manifest.read_text())
            assert online.digest(manifest)[:16]==folder.name
            for path,sha in job["sha256"].items():
                if path not in fingerprints:
                    fingerprints[path]=online.digest(Path(path))
                assert fingerprints[path]==sha,path
            for path,values in job["inputs"].items():
                s=Path(path).stat()
                assert [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino]==values,path
            assert job["hold"]=="observe" and job["args"][-2:]==["--ml-dest","L2"]
            r=online.read_run(job,folder)
            assert r["roi_insts"]==job["measure"]
            assert length(r["window"])==(r["warmup"],r["roi_insts"])
            checked[where]=(r["window"],r["cycles"])
            counts.setdefault(table,[0,0])[0]+=1
        assert checked[where]==(WINDOWS[name],cycles),where
        counts.setdefault(table,[0,0])[1]+=1
    assert len(checked)==845
    rows=[dict(table=k,unique_new=v[0],rows=v[1],reused=v[1]-v[0]) for k,v in counts.items()]
    write(OUT/"audit.csv",rows)
    print("Verified",len(checked),"completed windows and",len(fingerprints),"configuration inputs")


if __name__=="__main__":
    audit()
