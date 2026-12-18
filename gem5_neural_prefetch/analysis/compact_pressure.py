"""Read Fast and the complete system at the same gem5 counters."""
import json
from functools import lru_cache
from statistics import mean

from compact_live import ROOT, OUT, SEEDS, online, read


@lru_cache(None)
def stats(run):
    path=ROOT/run
    return online.read_run(json.loads((path/"complete.json").read_text()),path)


FIELDS="""roi_insts stats_extra_insts stats_instructions dram_bytes dram_read_bytes dram_write_bytes
          controller_avg_read_queue controller_avg_write_queue controller_read_retries
          l1d_mshr_blocked_cycles l2_mshr_blocked_cycles l3_mshr_blocked_cycles
          issue_full jobs_full xlat_hits xlat_misses xlat_rejected xlat_faults
          dtb_rdAccesses dtb_rdMisses rob_pending""".split()


def collect():
    rows=[]
    for rec in read(OUT/"live.csv")+read(OUT.parent/"compact_extra/live.csv"):
        for system in ("fast","full"):
            prefix="fast_" if system=="fast" else ""
            values=stats(rec[prefix+"run"])
            assert values["cycles"]==float(rec[prefix+"cycles"])
            assert values["dram_bytes_per_ki"]==float(rec[prefix+"dram_bytes_per_ki"])
            rows.append(dict(name=rec["name"],system=system,seed=rec["seed"],suite=rec["suite"],
                             **{key:values[key] for key in FIELDS}))
    assert len(rows)==350
    return rows


def group(label,rows):
    output=[]
    for system in ("fast","full"):
        batch=[r for r in rows if r["system"]==system]
        n=len(set(r["name"] for r in batch))
        assert len(batch)==n*len(SEEDS)
        row=dict(group=label,system=system,inputs=n)
        for k in FIELDS:
            seq=[r[k] for r in batch]
            if k.startswith("controller_avg"):
                row[k]=mean(seq)
            else:
                row[k]=sum(seq)/len(SEEDS)
        row["max_stats_extra"]=max(r["stats_extra_insts"] for r in batch)
        for k in ("l1d_mshr_blocked_cycles","l2_mshr_blocked_cycles","l3_mshr_blocked_cycles",
                  "dram_bytes","dram_read_bytes","dram_write_bytes"):
            row[k+"_per_ki"]=1000*row[k]/row["stats_instructions"]
        row["dtb_read_miss_pct"]=100*row["dtb_rdMisses"]/row["dtb_rdAccesses"]
        output.append(row)
    for r in output:
        x=output[0]["dram_bytes_per_ki"]
        r["traffic_change_pct"]=100*(r["dram_bytes_per_ki"]/x-1) if x else ""
    return output


if __name__=="__main__":
    rows=collect()
    blocks={"all":rows}
    for k in ("A study","graph","numerical","regular"):
        blocks[k]=[r for r in rows if r["suite"]==k]
    for name in sorted(set(r["name"] for r in rows)):
        blocks[name]=[r for r in rows if r["name"]==name]
    result=[r for name,batch in blocks.items() for r in group(name,batch)]
    online.write(OUT/"pressure.csv",result)
