"""How long does a useful pointer path survive in limited space?

Diagnostic replay of the complete Fast traces, separate from all selection.
The probe returns hits before Gate A. Reach counts distinct residual loads
with enough lead to cover service plus the indicated delay. It is an
opportunity count, not a prediction of live coverage or saved CPU cycles.

Track the offer that wrote a hit by matching the PC tag, byte address and
encoded age to retired, value-linked visits. Age starts at the last load
needed to *offer* the path, before the write pipeline. Count only loads
retired strictly before the lookup. Reuse is the separate retirement-order
distance between the source of that path and the triggering demand.
Where multiple offers remain possible, report bounds instead of assuming
the most recent one survived. A read-side age limit suppresses old hits
without changing the history or giving any write slot back.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from link_opportunity import links
from path_data import read_config
from retain_inputs import EVAL
from retain_memory import DELAYS, TRACES, description
from retain_runs import IMAGES, OUT, RAW, TRAIN, online
from temporal_fit import HORIZON, target


def keys(trace, idx, cycle):
    return np.rec.fromarrays((trace[idx, 0].astype(np.uint16), trace[idx, 1],
                              cycle.astype(np.uint64)), names="tag,va,cycle")


def offers(trace, cfg):
    """Index possible writes before conflicts, write drops or replacement."""
    va = trace[:, 1]
    line = va >> 6
    visits = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    last = cfg["start"] + cfg["length"] - 1
    valid = np.ones(max(0, len(visits) - last), dtype=bool)
    linked = links(va, trace[:, 9], visits[:-1], visits[1:]) >= 0
    # A row needs just its first storable hop. An unlinked subsequent
    # hop ends the prefix but does not cancel the write.
    for hop in range(cfg["start"]):
        valid &= linked[hop:hop+len(valid)]
    i = np.flatnonzero(valid)
    diff = line[visits[i+cfg["start"]]].astype(np.int64) - line[visits[i]].astype(np.int64)
    limit = 1 << (cfg["bits"] - 1)
    i = i[(diff >= -limit) & (diff < limit)]
    src, stamp = visits[i], visits[i+last]
    k = keys(trace, src, trace[stamp, 4])
    order = np.lexsort((k.va, k.tag))  # stable within key, including same-cycle ties
    return k[order], src[order], stamp[order]


def ages(trace, index, x, latency, drops):
    """Bound which offer produced each hit, including the saturated age bin."""
    k, src, stamp = index
    q, now, b = x[:, 0, [0, 1, 8]].astype(np.int64).T
    q -= 1
    # logbin(uint32_t(now - stamp) >> 8), saturated at 15. If the
    # 32-bit timer could wrap, use all prior offers as safe bounds.
    wrap = now - int(trace[0, 4]) >= 2**32
    minimum = np.where((b == 0) | wrap, 0, 1 << (b + 7))
    maximum = np.where((b == 15) | wrap, now, (1 << (b + 8)) - 1)
    earliest = np.maximum(0, now - maximum)
    latest = now - np.maximum(latency + 1, minimum)
    first = np.searchsorted(k, keys(trace, q, earliest))
    last = np.searchsorted(k, keys(trace, q, latest), side="right") - 1
    if np.any(first > last):
        raise ValueError("No retired offer matches the probe's hit age")
    # Every same-key offer replaces a resident copy. An eight-entry FIFO
    # publishing one write per cycle adds at most seven cycles. Legacy
    # admission can reject an offer while a previous same-key write is
    # still pending. In that case keep both bounds. Learned admission
    # arbitrates at publication after all preceding writes have landed.
    if not drops:
        cycle = k.cycle[last].astype(np.int64)
        ready = now > cycle + latency + 7
        previous = k.cycle[np.maximum(first, last-1)].astype(np.int64)
        certain = ready & ((latency == 5) | (cycle > previous + latency + 7))
        first[certain] = last[certain]
    retired = np.searchsorted(trace[:, 4], now, side="left")
    lower = retired - 1 - stamp[last]
    upper = retired - 1 - stamp[first]
    assert np.all((lower >= 0) & (lower <= upper) & (src[last] < q))
    return lower, upper, q - src[last], now - k.cycle[last].astype(np.int64)


def probe(name, cfg, arm, tmp):
    # Same query path as retain_fit.probe with isolated scratch files, so
    # size comparisons cannot overwrite the samples used for calibration.
    env = dict(os.environ)
    env.pop("RETAIN_IMAGE", None)
    n = bits = 0
    if arm in IMAGES:
        image = OUT / IMAGES[arm]
        env["RETAIN_IMAGE"] = str(image)
        n, bits = map(int, image.read_text().split()[:2])
    geometry = description(cfg, arm, n, bits, 0)
    args = [cfg["slots"], cfg["rate"], HORIZON, cfg["bits"], cfg["length"],
            cfg["start"], cfg["age"]]
    path = tmp / "hits.bin"
    stats = json.loads(subprocess.check_output(
        [RAW/"queries", TRACES/name/"trace.bin", path, *map(str, args)], env=env))
    x = np.fromfile(path, "<u8").reshape(-1, cfg["length"], 21)
    path.unlink()
    assert len(x) == stats["hits"]
    return x, geometry, stats


def summarize(name):
    cfg = read_config()
    trace = np.memmap(TRACES/name/"trace.bin", "<u8", "r").reshape(-1, 10)
    index = offers(trace, cfg)
    rows, cuts = [], []
    with TemporaryDirectory(dir=RAW) as folder:
        for slots in (cfg["slots"] // 4, cfg["slots"] // 2, cfg["slots"]):
            reference = {}
            for arm in ("memo", *IMAGES):
                x, model, stats = probe(name, dict(cfg, slots=slots), arm, Path(folder))
                lo, hi, reuse, cycles = ages(trace, index, x, model["write_latency"], stats["drops"])
                info = dict(name=name, train_input=int(name in TRAIN), slots=slots, arm=arm,
                            state_bytes=model["state_bytes"], write_latency=model["write_latency"],
                            **stats, exact_hits=int((lo == hi).sum()))
                for metric, values in (("age_loads", lo), ("age_cycles", cycles),
                                       ("reuse_loads", reuse)):
                    for p in (10, 50, 90):
                        info[f"{metric}_lower_p{p}"] = int(np.percentile(
                            values, p, method="nearest")) if len(values) else ""
                for delay in DELAYS:
                    i, j = np.nonzero(target(x, delay))
                    ids, inv = np.unique(x[i, j, 2], return_inverse=True)
                    old = reference.setdefault(delay, ids)
                    gained = np.setdiff1d(ids, old, assume_unique=True)
                    lost = np.setdiff1d(old, ids, assume_unique=True)
                    # One timely young hit suffices to preserve the entire load.
                    young_lo = np.full(len(ids), len(trace))
                    young_hi = young_lo.copy()
                    np.minimum.at(young_lo, inv, lo[i])
                    np.minimum.at(young_hi, inv, hi[i])
                    meta = dict(name=name, slots=slots, arm=arm, delay=delay, reach=len(ids))
                    rows.append(dict(**info, delay=delay, reach=len(ids),
                                     gained_vs_memo=len(gained), lost_vs_memo=len(lost),
                                     net_vs_memo=len(ids)-len(old),
                                     pending=int(trace[ids.astype(int)-1, 8].sum())))
                    for cap in (1 << 8, 1 << 12, 1 << 16):
                        cuts.append(dict(**meta, max_age_loads=cap,
                                         older_hits_min=int((lo > cap).sum()),
                                         older_hits_max=int((hi > cap).sum()),
                                         lost_reach_min=int((young_lo > cap).sum()),
                                         lost_reach_max=int((young_hi > cap).sum())))
    return rows, cuts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(summarize, [*TRAIN, *EVAL]))
    online.write(OUT/"distance.csv", [r for rows, _ in results for r in rows])
    online.write(OUT/"distance_cuts.csv", [r for _, cuts in results for r in cuts])
