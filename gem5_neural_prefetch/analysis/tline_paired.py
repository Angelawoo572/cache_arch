"""Paired initial and follow-up measurements. Equal weight per program input."""
from statistics import geometric_mean, stdev

from tline_live import OUT, SEEDS, write
from tline_figures import canvas, text, band, save, read, color, value, JADE, BLUE, INK, RED, MUTE, RULE, GRAY


def group(r):
    family=r["family"]
    if family=="List":
        return "First walk" if r["description"].startswith("First") else "Repeated list"
    if family=="Indirect":
        return "Hash" if "hash" in r["description"].lower() else "Index and CSR"
    if family=="Numerical":
        return r["description"]
    return family


def measure():
    old={(r["name"],r["seed"]):r for r in read("transfer_live")}
    new=read("priority_live")
    assert len(new)==len(old)==175
    labels=list(dict.fromkeys(group(r) for r in new))
    stats=[]
    for label in labels+["All"]:
        rows=[r for r in new if label in ("All",group(r))]
        entry=dict(group=label,inputs=len(rows)//len(SEEDS))
        for r in rows:
            before=old[r["name"],r["seed"]]
            for k in ("name","seed","window","prior_run","prior_cycles","fast_run","fast_cycles",
                      "nopf_cycles","roi_insts","original_misses","load_commits"):
                assert before[k]==r[k]
        for field,base in (("initial","prior_cycles"),("priority","prior_cycles"),
                           ("full","fast_cycles"),("no_prefetch","nopf_cycles"),
                           ("scheduling","cycles")):
            ratios=[]
            for s in SEEDS:
                values=[]
                for r in rows:
                    if int(r["seed"])!=s:
                        continue
                    prior=old[r["name"],r["seed"]]
                    a=prior if field=="initial" else r
                    values.append(float(prior[base])/float(a["cycles"]))
                ratios.append(geometric_mean(values))
            entry[field+"_pct"]=100*(geometric_mean(ratios)-1)
            entry[field+"_sd_pp"]=100*stdev(ratios)
        for k in ("tl_deferred","tl_updates","tl_proposed","tl_old","cycles_saved",
                  "pending_saved","gained","lost","net","neither_pending_saved"):
            entry[k]=sum(float(r[k]) for r in rows)/len(SEEDS)
        entry["identical_cycles"]=sum(r["cycles"]==old[r["name"],r["seed"]]["cycles"] for r in rows)
        stats.append(entry)
    write(OUT/"paired.csv",stats)
    return stats


def chart(stats):
    fig,ax=canvas(12.6,8.55)
    text(ax,.44,.45,"What changed when key walks got priority?",18,INK,True)
    text(ax,.45,.9,"Full gem5 runs   /   Five fits per input   /   The two timeline columns use the same prior system as their baseline.",10,MUTE)
    text(ax,.45,1.53,"INPUT",9.5,BLUE,True)
    text(ax,3.39,1.53,"INCREMENTAL IPC (%)",9.5,BLUE,True)
    text(ax,8.25,1.53,"FULL SYSTEM",9.5,BLUE,True)
    for x,word in ((2.7,"Count"),(4.4,"Initial"),(5.96,"Priority"),(7.53,"SD (pp)"),(9.68,"vs Fast (%)"),(11.93,"vs NoPF (%)")):
        text(ax,x,1.92,word,9.5,MUTE,True,"right")
    for i,r in enumerate(stats):
        y=2.35+i*.386
        total=r["group"]=="All"
        if i%2==0 or total:
            band(ax,.27,y-.18,11.99,.36,GRAY if not total else "#E3F2EF")
        text(ax,.45,y,r["group"],10,INK,total)
        text(ax,2.7,y,str(r["inputs"]),10,INK,total,"right")
        for x,key in ((4.4,"initial_pct"),(5.96,"priority_pct"),(7.53,"priority_sd_pp"),
                      (9.68,"full_pct"),(11.93,"no_prefetch_pct")):
            v=r[key]
            sd=key.endswith("_pp")
            c=INK if sd else color(v)
            text(ax,x,y,value(v,not sd),10,c,total or key=="priority_pct","right")
    band(ax,.32,6.52,11.92,.012,RULE)
    text(ax,.46,6.92,"4-way radix trie",10,BLUE,True)
    rows=read("radix_priority")
    for i,(kind,title) in enumerate((("self","1 head"),("self2","2 heads"),("cross","Cross"),("tcn","TCN"),("mlp","MLP"))):
        r,=[x for x in rows if x["kind"]==kind]
        x=2.96+1.98*i
        text(ax,x,6.92,title,9.6,INK,True,"center")
        text(ax,x,7.33,f"{float(r['initial_pct']):+.2f} → {float(r['priority_pct']):+.2f}%",9.5,MUTE,False,"center")
    text(ax,.46,7.33,"Initial → priority",9.6,MUTE)
    text(ax,.46,7.92,"The initial regression motivated this follow-up on the same inputs. Only the two development key streams set the threshold.",9,MUTE)
    text(ax,.46,8.24,"All uses the geometric mean of 35 input ratios. SD measures variation over fits. The prior system already includes the earlier A and B.",9,MUTE)
    save(fig,"paired")


if __name__=="__main__":
    chart(measure())
