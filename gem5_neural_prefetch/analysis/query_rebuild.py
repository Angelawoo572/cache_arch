"""Check unmodified controls against the simulator containing the new dispatcher."""
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from query_runs import OUT, SEEDS, one, online, setup
from retain_results import load, checked


def compare(task):
    n,a=task
    ref=load("micro_"+n+"__o0")
    ids=np.column_stack((ref.pc.view("u8"),ref.va.view("u8")))
    old=one((n,a,SEEDS[0]),True)
    again=one((n,a,SEEDS[0]),False,True)
    t,p=checked(old,ref,ids)
    u,q=checked(again,ref,ids)
    assert old["cycles"]==again["cycles"]
    assert np.array_equal(t,u) and np.array_equal(p,q)
    print(n,a,int(old["cycles"]),flush=True)
    return dict(name=n,arm=a,seed=SEEDS[0],loads=len(t),cycles=old["cycles"],
                outcome_diff=int((t!=u).sum()),pending_diff=int((p!=q).sum()),
                before=old["run"],after=again["run"])


if __name__=="__main__":
    assert "QUERY_CONTROL_BIN" not in os.environ
    setup()
    # Archived full model MLP cases can be looked up without setting an old
    # build. Newly captured cases only reuse the stored Fast+B reference.
    pairs=list(product(["unseen_tree","csr"],["b_only","old"]))
    pairs+=[("key_train2","b_only"),("key_train4","b_only")]
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(compare,pairs))
    online.write(OUT/"rebuild.csv",rows)
