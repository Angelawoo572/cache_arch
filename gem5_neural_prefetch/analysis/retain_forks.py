"""Offline fork diagnostics on four Fast traces. No fitting or simulator changes.

A visit groups consecutive retired loads on one 64-byte line. Each row counts
incoming transitions, once per destination visit. The residual subset requires
at least one residual load anywhere in that destination visit. All fractions
use counts of visits. Pending sums Fast ROB-head wait for residual loads.

A line match is a relaxed value equality test, not proof of a dependency.
Previous means the latest earlier line-linked departure from this parent line
in retirement order, with unlimited history. The key oracle knows the trie
layout and the current depth. Selecting a field does not supply its address
contents. A separate count checks whether the same field was seen before.
Timing uses first issue plus measured service as estimated return, and masks
unknown timestamps. These counts do not include predictor or issue latency.
"""
from collections import OrderedDict
import numpy as np

from link_opportunity import links
from retain_memory import OUT, TRACES
from online_runs import write


def previous(key):
    order = np.argsort(key, kind="stable")
    a, b = order[:-1], order[1:]
    same = key[a] == key[b]
    prior = np.full(len(order), -1, dtype=int)
    prior[b[same]] = a[same]
    return prior


def ratio(a, b):
    return int(a) / int(b) if b else ""


def keep_edges(trace,parent,field,child,miss,ready,correct):
    """Optimistic history of child addresses seen at retirement.

    One associative row per parent, four child slots. Update recency only on
    committed fields. A read at the parent miss sees strictly earlier commits.
    The layout and depth oracle is free. No future address populates a row.
    """
    va,value=trace[:,1],trace[:,9]
    callback=trace[parent,2]
    asks=np.flatnonzero(miss)
    asks=asks[np.argsort(callback[asks],kind="stable")]
    records=[]
    commits=trace[field,4]
    v=va[parent]>>6
    f=va[field]
    dest=value[field]
    for size in (64,128,256,512,1024,4096,16384,len(field)):
        cache=OrderedDict()
        ways=np.zeros(len(field),dtype=np.uint8)
        available=np.zeros(len(field),dtype=bool)
        i=0
        for j in asks:
            while i<len(field) and commits[i]<callback[j]:
                tag=v[i]
                if tag not in cache:
                    if len(cache)==size:cache.popitem(last=False)
                    cache[tag]={}
                else:cache.move_to_end(tag)
                cache[tag][f[i]]=dest[i]
                i+=1
            candidates=cache.get(v[j],{})
            ways[j]=len(candidates)
            available[j]=candidates.get(f[j])==dest[j]
        feasible=available & ready & correct & (trace[child,5]>0) & (trace[child,6]>0)
        timely=feasible & (trace[child,5]>=callback+trace[child,6]+49)
        records.append((size,ways,feasible,timely))
    return records


def decode(trace, edge, parent, field, child):
    """Recover the query load without using PC identities or key prediction accuracy."""
    va, value = trace[:, 1], trace[:, 9]
    route = int(np.bincount((va[child] & 63).astype(int)).argmax())
    assert route in (0, 32)
    # In trie.c the four fields precede the route or follow it.
    offset = (va[field] & 63).astype(int) - (8 if route == 0 else 0)
    # A query is a contiguous chain of outgoing pointers. Check that the
    # load immediately before its root belongs to the linear keys[] stream.
    start = np.flatnonzero(np.r_[True, np.diff(edge) != 1])
    before = parent[start] - 1
    addr = va[before]
    step = (before[:-1] >= 0) & (addr[1:] == addr[:-1] + 8)
    verified = np.r_[False, step] | np.r_[step, False]
    run = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(edge)]))
    depth = np.arange(len(edge)) - start[run]
    key = before[run]
    valid = verified[run] & (depth < 32) & (offset >= 0) & (offset < 32) & (offset % 8 == 0)
    valid &= ((va[child] & 63) == route) & ((value[field] & 63) == 0)
    bits = (value[key] >> np.maximum(0, 62 - 2*depth).astype(np.uint64)) & 3
    correct = valid & (bits == offset // 8)
    return route,offset,depth,key,valid,correct


def trie(trace, edge, parent, field, child, prior):
    va,value=trace[:,1],trace[:,9]
    route,offset,depth,key,valid,correct=decode(trace,edge,parent,field,child)
    old = previous(va[field])
    known = (old >= 0) & (value[field[old]] == value[field])
    issue, service = trace[key, 5], trace[key, 6]
    returned = issue + service
    measured = valid & (issue > 0) & (service > 0)
    miss = measured & (trace[parent, 3] > 0) & (trace[parent, 2] > 0)
    dest = measured & (trace[child, 5] > 0)
    timed_field = measured & (trace[field, 5] > 0)
    ready = miss & (returned < trace[parent, 2])
    # A same-field visit may still be outstanding. Look for the latest
    # published value, even when a more recent observation has yet to retire.
    keys=np.rec.fromarrays((va[field],trace[field,4]),names="field,commit")
    asks=np.rec.fromarrays((va[field],trace[parent,2]),names="field,commit")
    order=np.argsort(keys,kind="stable")
    idx=np.searchsorted(keys[order],asks,side="left")-1
    published=field[order[idx]]
    stored=(idx>=0) & (va[published]==va[field]) & (value[published]==value[field])

    bounded=keep_edges(trace,parent,field,child,miss,ready,correct)

    def summarize(take):
        match = take & valid & (prior >= 0)
        last = match & (offset == offset[prior])
        # Same-line evidence can arrive after the child is already on its
        # way. Evaluate the opportunity at the parent miss, including the
        # observed child service. Assume free key decoding and unlimited
        # previous-field history. This is a feasibility diagnostic only.
        opportunity=take & correct & ready & stored & dest & (trace[child,6]>0)
        latest=trace[parent,2]+trace[child,6]
        timely={f"ready_timely_{d}":int(np.sum(opportunity & (trace[child,5]>=latest+d)))
                for d in (0,21,49,53)}
        for size,ways,feasible,on_time in bounded:
            if size==len(field):
                assert int((take & on_time).sum())==timely["ready_timely_49"]
                continue
            timely.update({f"multiple_{size}":int((take & (ways>1)).sum()),
                           f"known_{size}":int((take & feasible).sum()),
                           f"timely49_{size}":int((take & on_time).sum()),
                           f"timely49_multiple_{size}":int((take & on_time & (ways>1)).sum())})
        return dict(**timely,route_byte=route, key_cases=int((take & valid).sum()),
                    key_correct=int((take & correct).sum()),
                    key_frac=ratio((take & correct).sum(), (take & valid).sum()),
                    paired=int(match.sum()), paired_prev_correct=int(last.sum()),
                    paired_key_correct=int((match & correct).sum()),
                    key_correct_known_pointer=int((take & correct & known).sum()),
                    timed_fields=int((take & timed_field).sum()),
                    key_before_field_issue=int((take & timed_field & (returned < trace[field, 5])).sum()),
                    timed_children=int((take & dest).sum()),
                    key_before_child_issue=int((take & dest & (returned < trace[child, 5])).sum()),
                    timed_parent_misses=int((take & miss).sum()),
                    key_before_parent_miss=int((take & ready).sum()),
                    key_correct_pointer_ready_at_miss=int((take & correct & ready & stored).sum()))
    return summarize


def inspect(name):
    trace = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1, 10)
    va, residual, pending, value = trace[:, 1], trace[:, 7], trace[:, 8], trace[:, 9]
    line = va >> 6
    visits = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    src, dst = visits[:-1], visits[1:]
    count = np.add.reduceat(residual, visits)[1:]
    wait = np.add.reduceat(residual * pending, visits)[1:]
    exact = links(va, value, src, dst) >= 0
    word = links(line, value >> 6, src, dst)
    edge = np.flatnonzero(word >= 0)
    assert np.all(word[exact] >= 0)
    parent, field, child = src[edge], word[edge], dst[edge]
    prior = previous(line[parent])
    same = (prior >= 0) & (line[child] == line[child[prior]])
    oracle = trie(trace, edge, parent, field, child, prior) if name.startswith("radix") else None
    for group, mask in (("all", np.ones(len(src), bool)), ("residual", count > 0)):
        take = mask[edge]
        byte = mask & exact
        repeat = take & (prior >= 0)
        hit = take & same
        row = dict(name=name, group=group, transitions=int(mask.sum()),
                   exact=int(byte.sum()), line=int(take.sum()),
                   exact_frac=ratio(byte.sum(), mask.sum()), line_frac=ratio(take.sum(), mask.sum()),
                   residual_loads=int(count[mask].sum()), pending=int(wait[mask].sum()),
                   exact_residual=int(count[byte].sum()), line_residual=int(count[edge[take]].sum()),
                   exact_pending=int(wait[byte].sum()), line_pending=int(wait[edge[take]].sum()),
                   prev_cases=int(repeat.sum()), prev_child_correct=int(hit.sum()),
                   prev_child_frac=ratio(hit.sum(), repeat.sum()))
        if oracle:
            row.update(oracle(take))
        yield row


if __name__ == "__main__":
    names = ("tree", "unseen_tree", "radix4", "radix_base")
    write(OUT/"forks.csv", [row for name in names for row in inspect(name)])
