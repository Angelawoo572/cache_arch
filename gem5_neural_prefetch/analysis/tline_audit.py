"""Packed A storage and paired input experiments. Byte estimates exclude wiring."""
from collections import defaultdict
from statistics import mean, stdev
from math import ceil
from tline_data import OUT, COMPACT, chosen, read, write
from tline_figures import canvas, text, band, save, LABELS, JADE, BLUE, INK, RED, MUTE, PALE, GRAY, RULE


def storage(s,span):
    # Full 64-bit virtual byte addresses, per-row byte packing.
    line=64-6
    row=16+line+2*32+4+4+1+4*(line+4*4)
    visit=line+64+16+4+1
    pending=row+64+(s-1).bit_length()
    # Charge even the source line in the event record.
    mark=16+line+64+4*line
    # Three values, read cycle, retirement count, busy-until, four ring
    # head/count pairs, field count, dimensions, policy, cutoff and degree.
    control=3*64+3*64+4*2*8+8+4*16+32+8
    return dict(table=s*ceil(row/8),visits=(span+2)*ceil(visit/8),
                pending=8*ceil(pending/8),edges=16*ceil(mark/8),control=ceil(control/8))


def hardware():
    old,=[r for r in read(COMPACT/"hardware.csv") if int(r["chosen"])]
    fixed=int(old["total_over_fast"])
    geom=chosen()
    span=int(geom["first"])+3*int(geom["spacing"])
    selected=read(OUT/"selected.csv")
    result=[]
    for kind in LABELS:
        data=[r for r in selected if r["kind"]==kind]
        assert len(data)==5
        r=data[0]
        parts=storage(int(geom["slots"]),span)
        for k in ("image_bytes","state_bytes","scratch_bytes"):
            parts[k]=int(r[k])
        added=sum(parts.values())
        result.append(dict(kind=kind,**parts,added=added,prior_over_fast=fixed,
                           total_over_fast=added+fixed,priority_control=1,
                           priority_over_fast=added+fixed+1,cycles=int(r["cycles"]),
                           earliest=int(r["cycles"])+4,macs=int(r["macs"]),params=r["params"]))
    write(OUT/"hardware.csv",result)
    curve=[]
    for g in read(OUT/"geometry.csv"):
        parts=storage(int(g["slots"]),int(g["first"])+3*int(g["spacing"]))
        curve.append(dict(**g,**parts,common_bytes=sum(parts.values())))
    write(OUT/"storage.csv",curve)
    return result


def inputs():
    full=read(OUT/"selected.csv")
    ablate=read(OUT/"inputs.csv")
    groups=defaultdict(dict)
    for r in full+ablate:
        groups[r["kind"],r["inputs"]][int(r["seed"])]=float(r["objective"])
    details=[]
    for (kind,mode),vs in groups.items():
        base=groups[kind,"all"]
        diffs=[vs[s]-base[s] for s in vs]
        assert len(vs)==5
        details.append(dict(kind=kind,inputs=mode,mean=mean(vs.values()),sd=stdev(vs.values()),
                            delta=mean(diffs),paired_sd=stdev(diffs)))
    write(OUT/"sensitivity.csv",details)
    return details


def chart(cost,sensitivity):
    rows={r["kind"]:r for r in cost}
    values={(r["kind"],r["inputs"]):r for r in sensitivity}
    names=list(LABELS)
    fig,ax=canvas(12.5,6.6)
    text(ax,.43,.45,"How much does event order add?",18,INK,True)
    text(ax,.44,.9,"Development replay   /   Integer scores on the last quarter of each training input   /   Five fits",10,MUTE)
    text(ax,.44,1.55,"Equal candidates, different encoders",12,INK,True)
    text(ax,6.95,1.55,"Retrain without one signal",12,INK,True)
    text(ax,.44,1.99,"Encoder",9,MUTE)
    text(ax,3.36,1.99,"Proxy F1  ±  SD",9,MUTE)
    text(ax,5.97,1.99,"Earliest",9,MUTE,ha="right")
    for i,k in enumerate(names):
        y=2.39+.39*i
        if i%2==0:
            band(ax,.3,y-.18,5.82,.36,GRAY)
        a=values[k,"all"]
        text(ax,.44,y,LABELS[k],9.5,INK)
        text(ax,3.36,y,f'{a["mean"]:.4f}  ±  {a["sd"]:.4f}',9.5,JADE if k.startswith("self") else INK)
        text(ax,5.97,y,str(rows[k]["earliest"])+" cy",9.5,INK,ha="right")
    modes=[("no_order","Ordered training"),("no_age","Age, gaps, stability"),("no_distance","Hop and distance"),
           ("no_link","Pointer evidence"),("no_pc","PC context"),("no_service","Service time")]
    text(ax,6.95,1.99,"Signal removed",9,MUTE)
    cols=("self","self2","mlp")
    for j,lab in enumerate(("1 head","2 heads","MLP")):
        text(ax,9.57+j*1.0,1.99,lab,9,MUTE,ha="center")
    for i,(m,title) in enumerate(modes):
        y=2.39+.45*i
        text(ax,6.95,y,title,9,INK)
        for j,k in enumerate(cols):
            x=9.57+j*1.0
            if (k,m) not in values:
                text(ax,x,y,"—",10,MUTE,ha="center")
                continue
            v=values[k,m]["delta"]
            c=JADE if v>0 else RED
            band(ax,x-.48,y-.212,.96,.424,c,.04+min(.3,abs(v)*6))
            text(ax,x,y,f"{v:+.4f}",9,c,ha="center")
    text(ax,6.95,5.17,"Change in proxy F1 from retraining. Lower is worse.",9,MUTE)
    band(ax,.34,5.55,11.75,.012,RULE)
    text(ax,.44,5.9,"Proxy F1 rewards unique timely loads that the prior system missed. It comes from replay. IPC is measured separately in gem5.",9.3,INK)
    text(ax,.44,6.23,"Earliest includes the lookup and first handoff. Queue, translation and memory service add more cycles.",9.3,MUTE)
    save(fig,"signals")


if __name__=="__main__":
    chart(hardware(),inputs())
