"""Offline diagnostics for one-hop value forwarding and longer pointer paths.

A visit consists of consecutive retired loads to one virtual 64-byte line.
A transition is linked when one of the first three returned words equals the
first byte address of the next visit, exactly as in path_memory.hh. If several
match, attribute the transition to the first matching word in retirement order.
Equality supports a link but does not establish register dependence.

A residual is a NoPF miss that Fast missed or served late and Fast+B did not
serve on time. Pending counts Fast ROB-head cycles waiting for the issued load.
All timing uses the Fast execution. Lead is the destination residual's issue
cycle minus an observed source event, so a negative lead is already late.
Feasible means lead >= destination Fast service, before any predictor,
translation or queue cost. Report missing timestamps separately. The miss
anchor assumes advance knowledge of the destination and is an optimistic
bound. Neither future values nor these diagnostic labels enter inference.

First and repeat refer to prior visits to the source line in this window.
Forks count source keys (16-bit PC tag, byte address) with multiple verified
destination lines over the whole trace. Path agreement compares to the
previous linked occurrence of the same key, with no capacity or port limit.
It requires the full previous prefix to have retired before the new lookup.
Each hop is a separate diagnostic and counts can overlap across hops.
"""
import numpy as np

from online_runs import write
from path_data import EVAL, TRACES
from relay_fit import TRAIN
from relay_inputs import NEW
from temporal_trials import ROOT

OUT = ROOT / "measurement/brain/relay"


def links(va, value, src, dst):
    word = np.full(len(src), -1, dtype=int)
    for off in range(3):
        i = np.flatnonzero((word < 0) & (src + off < dst))
        i = i[value[src[i] + off] == va[dst[i]]]
        word[i] = src[i] + off
    return word


def history(pc, va, src, dst, linked):
    """Return the previous linked transition and whole-window fork membership."""
    previous = np.full(len(src), -1, dtype=int)
    fork = np.zeros(len(src), dtype=bool)
    idx = np.flatnonzero(linked)
    if not len(idx):
        return previous, fork, 0, 0
    tag = pc[src] & 0xffff
    # Stable tie order retains dynamic sequence within a source key.
    order = idx[np.lexsort((va[src[idx]], tag[idx]))]
    left, right = order[:-1], order[1:]
    same = (tag[left] == tag[right]) & (va[src[left]] == va[src[right]])
    previous[right[same]] = left[same]
    begin = np.r_[True, ~same]
    offsets = np.flatnonzero(begin)
    children = va[dst[order]] >> 6
    multiple = np.minimum.reduceat(children, offsets) != np.maximum.reduceat(children, offsets)
    fork[order] = multiple[begin.cumsum()-1]
    return previous, fork, len(offsets), int(multiple.sum())


def timing(base, trace, src, word, first, residual_ids, edge):
    # Restrict all trigger comparisons to the very same linked residual loads.
    # A destination visit may have multiple such loads.
    source = src[edge]
    pointer = word[edge]
    issue = trace[:, 5].astype("i8")
    service = trace[:, 6].astype("i8")
    t = issue[residual_ids]
    cost = service[residual_ids]
    response = np.where((issue[pointer] > 0) & (service[pointer] > 0),
                        issue[pointer] + service[pointer], 0)
    anchors = {
        "source_miss": np.where(trace[source, 3], trace[source, 2], 0),
        "source_commit": trace[source, 4],
        "pointer_response": response,
        "pointer_commit": trace[pointer, 4],
    }
    new = first[edge]
    for group, take in (("all", np.ones(len(edge), bool)), ("first", new), ("repeat", ~new)):
        for event, at in anchors.items():
            good = take & (at > 0) & (t > 0) & (cost > 0)
            lead = t[good] - at[good].astype("i8")
            enough = lead >= cost[good]
            pending = trace[residual_ids[good], 8]
            row = dict(**base, source=group, event=event, residual=int(take.sum()),
                       measured=len(lead), missing=int(take.sum())-len(lead),
                       before_issue=int((lead > 0).sum()), feasible=int(enough.sum()),
                       pending=int(pending.sum()), feasible_pending=int(pending[enough].sum()))
            for q in (10, 50, 90):
                row[f"lead_p{q}"] = int(np.percentile(lead, q, method="nearest")) if len(lead) else ""
            yield row


def paths(base, trace, starts, linked, previous, counts):
    """Test whether more depth preserves verified links and old destinations."""
    lines = trace[starts, 1] >> 6
    commit = trace[starts, 4]
    miss = np.where(trace[starts, 3], trace[starts, 2], 0)
    prior = np.flatnonzero(previous >= 0)
    chain = np.flatnonzero(linked)
    # Eight positions cover the hardware's maximum number of stored hops.
    for hop in range(1, 9):
        if hop > 1:
            chain = chain[chain + hop < len(starts)]
            chain = chain[linked[chain + hop - 1]]
            prior = prior[prior + hop < len(starts)]
            prior = prior[linked[prior + hop - 1] & linked[previous[prior] + hop - 1]]
        old = previous[prior] + hop
        same = lines[old] == lines[prior + hop]
        visible = (miss[prior] > 0) & (commit[old] < miss[prior])
        end = counts[prior + hop]
        yield dict(**base, hop=hop, chains=len(chain),
                   residual=int(counts[chain + hop].sum()), prior_chains=len(prior),
                   same_target=int(same.sum()), prior_visible=int(visible.sum()),
                   same_visible=int((same & visible).sum()),
                   visible_residual=int(end[visible].sum()),
                   same_visible_residual=int(end[same & visible].sum()))


def inspect(name, summary, times, depth, fields):
    base = dict(name=name, early=int(name in TRAIN))
    trace = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1, 10)
    pc, va, _, _, _, _, _, residual, pending, value = trace.T
    lines = va >> 6
    starts = np.flatnonzero(np.r_[True, lines[1:] != lines[:-1]])
    src, dst = starts[:-1], starts[1:]
    word = links(va, value, src, dst)
    linked = word >= 0
    previous, fork, keys, forks = history(pc, va, src, dst, linked)
    first = np.zeros(len(src), bool)
    first[np.unique(lines[src], return_index=True)[1]] = True
    counts = np.add.reduceat(residual, starts)
    dest = counts[1:]
    stalls = np.add.reduceat(residual * pending, starts)[1:]
    summary.append(dict(
        **base, loads=len(trace), visits=len(starts), transitions=len(src), linked=int(linked.sum()),
        linked_keys=keys, fork_keys=forks, fork_links=int(fork.sum()),
        first_links=int((first & linked).sum()), repeat_links=int((~first & linked).sum()),
        residual=int(residual.sum()), residual_pending=int((residual*pending).sum()),
        linked_residual_visits=int((linked & (dest > 0)).sum()),
        multiple_residual_visits=int((linked & (dest > 1)).sum()),
        linked_residual=int(dest[linked].sum()), linked_pending=int(stalls[linked].sum()),
        first_residual=int(dest[first & linked].sum()),
        repeat_residual=int(dest[~first & linked].sum()),
        fork_residual=int(dest[fork].sum())))
    # Map each residual back to its incoming transition, excluding visit zero.
    ids = np.flatnonzero(residual)
    edge = np.searchsorted(starts, ids, side="right") - 2
    valid = np.flatnonzero(edge >= 0)
    keep = valid[linked[edge[valid]]]
    assert len(keep) == int(dest[linked].sum())
    times.extend(timing(base, trace, src, word, first, ids[keep], edge[keep]))
    depth.extend(paths(base, trace, starts, linked, previous, counts))
    hits = np.flatnonzero(linked)
    offsets = va[word[hits]] & 63
    for offset in np.unique(offsets):
        subset = hits[offsets == offset]
        fields.append(dict(**base, field_byte=int(offset), links=len(subset),
                           field_pcs=len(np.unique(pc[word[subset]])),
                           fork_links=int(fork[subset].sum()),
                           field_pending=int(pending[word[subset]].sum()),
                           dest_residual=int(dest[subset].sum()),
                           dest_pending=int(stalls[subset].sum())))


if __name__ == "__main__":
    tables = {k: [] for k in ("opportunity", "timing", "paths", "fields")}
    for name in dict.fromkeys([*TRAIN,*EVAL,*NEW]):
        inspect(name, *tables.values())
    for key, rows in tables.items():
        write(OUT/f"link_{key}.csv", rows)
