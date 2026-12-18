"""Neural retention with a wide tie region for similar paths.

Fit a separate one-dimensional tanh network per feature. The sum of their
outputs and an intercept predict the chance that the next source lookup has
at least one usable target, averaging the two handoff assumptions. All four-
bit inputs can be tabulated exactly before quantization. The average over
the five training seeds therefore needs only one export and no extra ports.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import mean

import numpy as np
from retain_memory import (DELAYS, FEATURES, OUT, RAW, TRAIN, description,
                           inspect, read_config, verify, write)
from temporal_trials import SEEDS


# Keep the same hardware lookup order. Inputs omitted from a mask have
# zero-valued tables and are included in the conservative storage estimate.
MASKS = {"span": (2,), "cadence": (1,2), "service": (0,2,3),
         "prefix": (0,1,2,3), "full": tuple(range(len(FEATURES)))}
QUANTILES = {"low": (.10,), "mid": (.20,), "high": (.30,),
             "graded": (.10,.20,.30)}


def aggregate(data,mask):
    # Identical input vectors have identical logits. Combine their gradients
    # without subsampling, giving each training program equal total mass.
    w = np.concatenate([np.full(len(a),1/(len(a)*len(data))) for a in data])
    rows = np.concatenate(data)
    y = (rows[:,9:]>0).mean(axis=1)
    key = np.zeros(len(rows),dtype=np.uint32)
    for j in mask:
        key = (key<<4)|rows[:,j]
    _,first,ix = np.unique(key,return_index=True,return_inverse=True)
    ix = ix.ravel()
    weight = np.bincount(ix,w)
    credit = np.bincount(ix,w*y)/weight
    return rows[first][:,mask],weight,credit


def train(x,weight,credit,width,seed):
    # All sixteen feature levels are evaluated together. Only their summed
    # logits depend on the number of unique examples. Match the earlier
    # temporal optimizer's 128-update, 0.04 learning-rate setting.
    rng = np.random.default_rng(seed)
    k = x.shape[1]
    p = [rng.normal(size=(k,width)),rng.uniform(-1,1,(k,width)),
         rng.normal(size=(k,width))/np.sqrt(k*width),np.zeros(1)]
    m,v = [[np.zeros_like(t) for t in p] for _ in range(2)]
    values = np.linspace(-1,1,16)[None,:,None]
    ids = x.T.astype(int)+16*np.arange(k)[:,None]
    for step in range(1,129):
        w,b,h,bias = p
        z = np.tanh(w[:,None]*values+b[:,None])
        table = np.sum(z*h[:,None],axis=2)
        logit = table.ravel()[ids].sum(axis=0)+bias
        dy = (1/(1+np.exp(-np.clip(logit,-30,30)))-credit)*weight
        dt = np.stack([np.bincount(s,dy,minlength=16) for s in x.T])[:,:,None]
        dz = dt*h[:,None]*(1-z*z)
        grads = [(dz*values).sum(axis=1),dz.sum(axis=1),(dt*z).sum(axis=1),
                 dy.sum(keepdims=True)]
        for a,u,r,g in zip(p,m,v,grads):
            u *= .9
            u += .1*g
            r *= .999
            r += .001*g*g
            a -= .04*(u/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
    # Per-input means and the intercept are constants across offers and fold
    # into the final thresholds. Center by midrange for byte quantization.
    return np.sum(np.tanh(w[:,None]*values+b[:,None])*h[:,None],axis=2)


def fit(data,mask,width):
    x,weight,credit = aggregate(data,mask)
    raw = np.mean([train(x,weight,credit,width,s) for s in SEEDS],axis=0)
    raw -= (raw.min(axis=1)+raw.max(axis=1))[:,None]/2
    lut = np.zeros((max(mask)+1,16),dtype=int)
    lut[list(mask)] = np.rint(raw*(127/max(1e-12,np.abs(raw).max()))).astype(int)
    sums = lut[np.array(mask),x].sum(axis=1)
    order = np.argsort(sums,kind="stable")
    return lut,sums[order],np.cumsum(weight[order])


def export(path,params,quantiles):
    lut,sums,mass = params
    # A bin tied at the chosen quantile stays in the upper group. The
    # lower group cannot evict a higher-scoring eligible incumbent.
    cuts = sums[np.searchsorted(mass,np.array(quantiles)*mass[-1])]-1
    bits = len(quantiles).bit_length()
    rows = [[len(lut),bits],*lut,cuts]
    path.write_text("".join(" ".join(map(str,r))+"\n" for r in rows))
    return lut,cuts


def main(jobs):
    # Requires the offers and compiled helpers from retain_memory.py.
    cfg = read_config()
    data = [np.fromfile(RAW/(n+".offers"),np.uint8).reshape(-1,11) for n in TRAIN]
    candidates = {"legacy":description(cfg,"legacy",0,0,0)}
    candidates["legacy"].update(mask="",width=0,quantiles="",levels=0)
    models = {}
    for (mask,features),width in product(MASKS.items(),(2,4)):
        params = fit(data,features,width)
        seen = set()
        for quant,levels in QUANTILES.items():
            arm = f"nn_{mask}_{width}_{quant}"
            lut,sums,mass = params
            path = RAW/(arm+".txt")
            model = export(path,params,levels)
            signature = tuple(model[1])
            if signature in seen:
                continue
            seen.add(signature)
            models[arm] = model
            row = description(cfg,arm,len(lut),len(levels).bit_length(),"21+51")
            row.update(mask=mask,width=width,quantiles=quant,
                       levels=len(np.unique(np.searchsorted(model[1],sums))))
            candidates[arm] = row
    tasks = [(cfg,arm,n) for arm,n in product(candidates,TRAIN)]
    with ThreadPoolExecutor(jobs) as pool:
        for arm,row in pool.map(inspect,tasks):
            candidates[arm].update(row)
    trials = list(candidates.values())
    keys = [n+"_reach_"+str(d) for n,d in product(TRAIN,DELAYS)]
    peaks = {k:max(1,max(t[k] for t in trials)) for k in keys}
    for t in trials:
        t["utility"] = mean(t[k]/peaks[k] for k in keys)
    # A constant score provides no evidence for learning a replacement policy.
    winner = max((r for r in trials[1:] if r["levels"]>1),
                 key=lambda r:(r["utility"],-r["extra_bytes"],-r["width"]))
    for t in trials:
        t["selected"] = int(t is winner)
    path = OUT/"alternate.txt"
    arm = winner["arm"]
    path.write_bytes((RAW/(arm+".txt")).read_bytes())
    checked = sum(verify(n,x,models[arm],path) for n,x in zip(TRAIN,data))
    write(OUT/"alternate_selection.csv",trials)
    print("Alternate",len(trials)-1,"distinct exports,",checked,"integer checks")
    for r in [trials[0],*sorted(trials[1:],key=lambda t:-t["utility"])[:4],winner]:
        print(r["arm"],r["levels"],round(r["utility"],5),r["extra_bytes"],
              [r[k] for k in keys])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=8)
    main(p.parse_args().jobs)
