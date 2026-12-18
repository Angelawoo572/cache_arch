"""Measure sources of committed comparisons on unchanged Fast runs."""
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
from query_runs import SEEDS, ROOT, captured, online, setup
from transfer_trials import build
from query_inputs import TEST

TREES = ('tree','branch_test','tree_confirm','unseen_tree')
OUT = ROOT/'measurement/brain/compare'
RAW = ROOT/'raw/brain/compare'


def capture(name):
    base = captured(name)['fast']
    job = build('micro_'+name+'__o0','fast',0)
    job.update(hold='observe', operand_format='integer-cc-v1')
    rec = online.run(job,'bst_operands')
    assert float(rec['cycles'])==float(base['cycles'])
    path=ROOT/rec['run']/'m5out/operands.bin'
    rows=np.memmap(path,dtype='<u8',mode='r').reshape(-1,28)
    t=np.memmap(ROOT/'raw/brain/temporal'/name/'trace.bin',dtype='<u8',mode='r').reshape(-1,10)
    loads=rows[(rows[:,5]&1)!=0]
    assert np.array_equal(loads[:,[1,6,7]],t[:,[0,1,9]])
    assert np.all(rows[1:,0]>rows[:-1,0])
    p=int(base['period'])
    assert np.array_equal(loads[:,4]//p,t[:,4])
    d=dict(name=name,run=rec['run'],cycles=rec['cycles'],period=p,loads=len(t),
           flags=int(np.sum((rows[:,5]&2)!=0)),events=len(rows),aligned=1)
    print(d,flush=True)
    return d


if __name__=='__main__':
    setup()
    os.environ['NP_LOG_OPERANDS']='1'
    RAW.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        online.write(OUT/'capture.csv',list(pool.map(capture,TREES)))
