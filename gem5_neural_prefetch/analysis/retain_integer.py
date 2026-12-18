"""Recalibrate the selected widths with the deployed integer kernels."""
import subprocess
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from path_encoders import Model
import retain_export
import retain_graph
import retain_sequence
import retain_extra
from retain_fit import (OUT, RAW, read, online, installed, FIXED, dataset,
                        read_config, FIELDS, gate_model, tokens, best, score, gate_input, pack)

MODULES={k:m for m in (retain_export,retain_extra,retain_graph,retain_sequence) for k in m.KINDS}


def reload(row):
    kind=row["kind"]
    weights=dict(np.load(RAW/(kind+str(row["seed"])+".npz")))
    return Model(kind,int(row["h"]),weights)


def delay(model,gate_cycles,x):
    n=x[:,0,12].astype(int)
    cost=MODULES[model.kind].cost
    cycles=np.array([0]+[cost(model.kind,model.hidden,i)["cycles"] for i in range(1,5)])
    return 2+(n+3)//4+gate_cycles+cycles[n]+5


def calibrate(row,v,q):
    s=int(row["seed"])
    m=reload(row)
    module=MODULES[m.kind]
    t=v.shape[1]
    gate,dim,cycles=gate_model(s)
    z=module.scores(m,tokens(v))
    spacing=int(installed(s,"b_only").read_text().split()[11])
    params=best((v,q),z,delay(m,cycles,v),spacing,score(gate,gate_input(v,dim)))
    c=module.cost(m.kind,m.hidden,t)
    cut=int(params["rank_cut"])
    image=module.export(m,cut)
    path=RAW/"verify.txt"
    path.write_text(image)
    test=subprocess.run([RAW/"wide_net",path,RAW/"verify.u8",str(t)],check=True,capture_output=True)
    assert list(map(int,test.stderr.split()))==[c["macs"],c["cycles"],c["rounds"],cut]
    assert np.array_equal(z,np.frombuffer(test.stdout,"<i4").reshape(z.shape)), (s,m.kind)
    spec=" ".join(str(read_config()[k]) for k in FIELDS)
    text=f"{spec} {params['degree']} {int(dim==9)}\n"+pack(gate,params["gate_cut"])+image
    dest=OUT/"models"/str(s)/(m.kind+".txt")
    if m.kind in FIXED:
        assert dest.read_text()==text
    else:
        dest.write_text(text)
    row.update(c,**params,full_delay=3+cycles+c["cycles"]+5,checked=z.size)
    return row


if __name__=="__main__":
    val,which=dataset("val")
    tokens(val).tofile(RAW/"verify.u8")
    rows=[calibrate(r,val,which) for r in read(OUT/"selected.csv")]
    for kind in MODULES:
        group=[r for r in rows if r["kind"]==kind]
        values=[r["calibration"] for r in group]
        for row in group:
            row.update(mean_score=mean(values),sd_score=stdev(values))
        first=group[0]
        print(kind,mean(values),stdev(values),first["full_delay"])
    print("Verified",sum(r["checked"] for r in rows),"scores including padding")
    online.write(OUT/"integer.csv",rows)
