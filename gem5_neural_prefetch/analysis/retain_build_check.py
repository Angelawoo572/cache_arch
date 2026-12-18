"""Check the expanded scorer dispatch against the first live gem5 build."""
import os
import numpy as np
from relay_results import load, checked
from retain_runs import OUT, TRAIN, SEEDS, one, online, setup


def compare(n,arm):
    s=SEEDS[0]
    ref=load(f"micro_{n}__o0")
    ids=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    original=os.environ["GEM5_BIN"]
    try:
        r=one((n,arm,s),True)
        os.environ["GEM5_BIN"]=os.environ["RETAIN_EXTRA_BIN"]
        replica=one((n,arm,s))
    finally:
        os.environ["GEM5_BIN"]=original
    assert r["run"]!=replica["run"]
    for k in ("cycles","learned_macs","learned_jump_proposed","learned_local_sent"):
        assert r.get(k,0)==replica.get(k,0)
    assert all(np.array_equal(a,b) for a,b in zip(checked(r,ref,ids),checked(replica,ref,ids)))
    print(n,arm,r["cycles"],"checked")
    return dict(name=n,arm=arm,seed=s,original=r["run"],replica=replica["run"],
                cycles=r["cycles"],matched_loads=len(ids))


if __name__=="__main__":
    setup()
    online.write(OUT/"build_check.csv",[compare("branch_train",a) for a in ("previous","gru")])
