"""Verify integer field scores and report the preceding ROB weighting trial."""
import subprocess
from statistics import mean,stdev
import numpy as np
from group_trials import read
from online_runs import write
from relay_fit import OUT, RAW, SEEDS, TRAIN
from path_inputs import OUT as PREVIOUS
from temporal_fit import score


def parity(model):
    out=[]
    for s in SEEDS:
        image=OUT/"models"/str(s)/(model+".txt")
        weights=np.loadtxt(image,dtype=int,skiprows=1)
        net=(weights[:,2:].T,weights[:,0],weights[:,1])
        for n in TRAIN:
            path=RAW/(n+".bin")
            x=np.fromfile(path,np.uint8).reshape(-1,12)
            cpp=np.frombuffer(subprocess.check_output([RAW/"unit",image,path]),"<i4")
            py=score(net,x[:,4:])
            assert np.array_equal(cpp,py)
            out.append(dict(seed=s,name=n,scores=len(py),min=int(py.min()),max=int(py.max())))
    write(OUT/("integer_"+model+".csv"),out)
    print(sum(r["scores"] for r in out),"integer scores checked")


def previous():
    data=read(PREVIOUS/"live.csv")
    index={(r["name"],r["arm"],int(r["seed"])):float(r["cycles"]) for r in data}
    out=[]
    for n in dict.fromkeys(r["name"] for r in data):
        diff=[100*(index[n,"path_time",s]/index[n,"path_rob",s]-1) for s in SEEDS]
        out.append(dict(name=n,weighted_vs_timing_pct=mean(diff),sd_pp=stdev(diff),
                        wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),
                        ties=diff.count(0)))
    write(OUT/"rob_previous.csv",out)


if __name__=="__main__":
    previous()
    for name in ("field","compact"):
        parity(name)
