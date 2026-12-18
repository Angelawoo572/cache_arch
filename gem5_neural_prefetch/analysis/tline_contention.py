"""Trace the resource cost of predicting 'do not issue' in development runs."""
import json
from statistics import geometric_mean, mean
from tline_live import ROOT, COMPACT, OUT, TRAIN, SEEDS, MODELS, read, setup, online, run
from tline_figures import canvas, text, band, save, LABELS, JADE, BLUE, INK, RED, MUTE, RULE, GRAY


def measure():
    old={(r["name"],int(r["seed"])):r for r in read(COMPACT/"training_live.csv")}
    detail=[]
    for n in TRAIN:
        for s in SEEDS:
            base=old[n,s]
            path=ROOT/base["run"]
            before=online.read_run(json.loads((path/"complete.json").read_text()),path)
            assert before["cycles"]==float(base["cycles"])
            for k in ("prior",*MODELS):
                live=before if k=="prior" else run(n,s,k)
                row=dict(name=n,kind=k,seed=s,ipc_ratio=before["cycles"]/live["cycles"])
                for metric in ("tl_hits","tl_updates","tl_grants","tl_proposed","tl_busy",
                               "tl_wait","mac_wait","mac_drops","busy","query_busy",
                               "query_keys","query_nodes","query_pointers_returned"):
                    row[metric]=live.get("learned_"+metric,0)
                detail.append(row)
    online.write(OUT/"contention_runs.csv",detail)
    table=[]
    for n in TRAIN:
        for k in ("prior",*MODELS):
            batch=[r for r in detail if r["kind"]==k and r["name"]==n]
            change=100*(geometric_mean(r["ipc_ratio"] for r in batch)-1)
            row=dict(name=n,kind=k,change_pct=change)
            for metric in batch[0]:
                if metric not in ("name","kind","seed","ipc_ratio"):
                    row[metric]=mean(r[metric] for r in batch)
            table.append(row)
    online.write(OUT/"contention.csv",table)
    return table


def plot(table):
    subset=[r for r in table if r["name"]=="key_train4"]
    fig,ax=canvas(12.6,6.65)
    text(ax,.45,.44,"A decision to stay silent still occupies the shared engine",17,INK,True)
    text(ax,.46,.91,"Four-way trie   /   Development window   /   Five fits   /   Changes relative to the previous full system",10,MUTE)
    cols=(.46,3.5,4.87,6.25,7.8,9.26,10.44)
    for i,(x,lab) in enumerate(zip(cols,["Encoder","Updates","Grants","Wait¹","Queue full","Walk busy","IPC change"])):
        text(ax,x,1.57,lab,9.6,MUTE,True,"left" if not i or i==6 else "right")
    for i,r in enumerate(sorted(subset,key=lambda r:r["mac_wait"])):
        y=2.01+i*.412
        if i%2==0:
            band(ax,.26,y-.192,11.99,.381,GRAY)
        text(ax,cols[0],y,LABELS.get(r["kind"],"Previous system"),9.6,INK)
        for x,metric in zip(cols[1:6],("tl_updates","tl_grants","mac_wait","mac_drops","query_busy")):
            v=r[metric]
            label=f"{v/1e6:.3f} M" if metric=="mac_wait" else (f"{v:,.1f}" if v else "0")
            text(ax,x,y,label,9.5,INK,ha="right")
        p=r["change_pct"]
        band(ax,10.14,y-.077,.97*abs(p)/30,.154,RED if p<0 else JADE,.9)
        text(ax,12.04,y,f"{p:+.3f}%" if p else "—",9.5,RED if p<0 else MUTE,True,"right")
    band(ax,.3,5.69,11.96,.012,RULE)
    text(ax,.45,6.02,"¹ Wait sums queued cycles across all learned operations. Multiple operations can wait at the same time.",9.4,INK)
    text(ax,.45,6.34,"Grants are new A proposals. Queue full counts failed MAC reservations. Walk busy counts contention on the existing key path.",9.2,MUTE)
    save(fig,"contention")


if __name__=="__main__":
    setup()
    plot(measure())
