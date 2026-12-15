"""Committed-stride pointer probes. Never use future target or root loads as payload."""

import argparse
import csv
import json
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import EARLY, FROZEN, LATER, RAW, ROOT, WINDOWS, boundary
from frozen_indicator import digest
from offset_oracle import LOAD
from scipy.signal import lfilter

OUT = ROOT / "measurement/relation"
DATA = RAW / "relation"
DISTANCES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
ENTRY = np.dtype(
    [
        ("ordinal", "<u4"),
        ("offset", "<i4"),
        ("root", "<u8"),
        ("target", "<u8"),
        ("service", "<u4"),
        ("valid", "<u4"),
    ]
)
TASKS = ("bfs", "cc")


def program(w):
    return w.split("_")[1]


def loads(w):
    return np.memmap(RAW / "m11" / w / "load.bin", mode="r", dtype=LOAD)


def graph(w):
    task = json.loads((ROOT / "sim/workloads.json").read_text())[w.split("__")[0]]
    args = task["args"].split()
    filename = ROOT.parent / args[args.index("-f") + 1]
    with filename.open("rb") as f:
        directed, _edges, n = struct.unpack("<?QQ", f.read(17))
    if directed or filename.suffix != ".sg":
        raise ValueError(
            "This image decoder requires the measured undirected, unweighted CSR format"
        )
    return np.memmap(filename, dtype="<i8", mode="r", offset=17, shape=(n + 1,)), filename


def write(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ("root_" + name + ".csv")).open("w") as f:
        c = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        c.writeheader()
        c.writerows(rows)


def observations(x):
    # Every pointer-width producer followed by a consumer using a nearby byte.
    step = x["va"][1:].astype("i8") - x["value"][:-1].astype("i8")
    ok = (x["bytes"][:-1] == 8) & (x["pc"][:-1] != x["pc"][1:]) & (np.abs(step) < 64)
    return Counter(zip(x["pc"][:-1][ok].tolist(), x["pc"][1:][ok].tolist(), step[ok].tolist()))


def identify(tag):
    early = {}
    scores = Counter()
    for w in EARLY:
        if program(w) != tag:
            continue
        x = loads(w)
        x = x[: np.searchsorted(x["commit"], boundary(w))]
        early[w] = x
        scores.update(observations(x))
    (producer, consumer, offset), support = scores.most_common(1)[0]
    strides = Counter()
    bases = Counter()
    events = 0
    for w, x in early.items():
        i = np.flatnonzero(x["pc"] == producer)
        events += len(i)
        strides.update(np.diff(x["va"][i].astype("i8")).tolist())
        # Discover the root array-base load needed only to relocate the .sg image.
        count = len(graph(w)[0])
        for lag in range(1, 9):
            j = i[i >= lag]
            diff = x["va"][j].astype("i8") - x["value"][j - lag].astype("i8")
            ok = (x["bytes"][j - lag] == 8) & (diff >= 0) & (diff < 8 * count) & (diff % 8 == 0)
            p, num = np.unique(x["pc"][j[ok] - lag], return_counts=True)
            for pc, n in zip(p, num, strict=True):
                bases[lag, int(pc)] += int(n)
    (lag, basepc), base_n = bases.most_common(1)[0]
    stride, stride_n = strides.most_common(1)[0]
    return {
        "program": tag,
        "producer": hex(producer),
        "consumer": hex(consumer),
        "offset": int(offset),
        "support": support,
        "producers": events,
        "stride": stride,
        "stride_support": stride_n,
        "base_lag": lag,
        "basepc": hex(basepc),
        "base_support": base_n,
    }


def published(x, i, consumer, initial, now):
    # Only consumer commits strictly before this query are visible. One learned
    # correction per static edge when the adjacent relation still fits a line.
    j = i[i + 1 < len(x)]
    j = j[x["pc"][j + 1] == consumer]
    v = x["va"][j + 1].astype("i8") - x["value"][j].astype("i8")
    compact = np.abs(v) < 64
    ticks = x["commit"][j[compact] + 1]
    updates = np.r_[initial, v[compact]]
    return updates[np.searchsorted(ticks, now, side="left")]


def estimate(service):
    # One quarter of the completed producer service enters the running estimate.
    if len(service) == 0:
        return np.zeros(0, "u4")
    y, _ = lfilter([0.25], [1.0, -0.75], service.astype("d"), zi=[0.75 * service[0]])
    return np.clip(np.rint(y), 1, 4095).astype("u4")


def image(x, i, desc, csr):
    # The graph reader builds index[u] = neighbor_base + 4 * offsets[u].
    # Reconstruct that immutable array from an already observed start pointer.
    lag = desc["base_lag"]
    j = i[i >= lag]
    j = j[x["pc"][j - lag] == int(desc["basepc"], 16)]
    if not len(j):
        raise ValueError("No committed root-array base was observed")
    first = j[0]
    origin = int(x["value"][first - lag])
    byte_offset = x["va"][i].astype("i8") - origin
    if (byte_offset % 8 != 0).any():
        raise ValueError("Misaligned pointer word in CSR image")
    which = (int(x["va"][first]) - origin) // 8
    start = int(x["value"][first]) - int(csr[which]) * 4
    # Later values are used solely for this consistency check, never to infer words.
    ix = byte_offset // 8
    if not ((ix >= 0) & (ix < len(csr))).all() or not np.array_equal(
        x["value"][i], start + 4 * csr[ix]
    ):
        raise ValueError("Immutable CSR image failed validation")
    return first, origin, start


def emit(w, desc):
    d = DATA / w
    d.mkdir(exist_ok=True, parents=True)
    x = loads(w)
    period = WINDOWS[w]["period"]
    source = int(desc["producer"], 16)
    consumer = int(desc["consumer"], 16)
    i = np.flatnonzero(x["pc"] == source)
    csr, path = graph(w)
    row = {
        "window": w,
        "producer": hex(source),
        "consumer": hex(consumer),
        "period": period,
        "producer_count": len(i),
        "consumer_count": int((x["pc"] == consumer).sum()),
        "graph_sha256": digest(path),
    }
    if not len(i):
        for mode in ["return", *[f"root_d{k}" for k in DISTANCES]]:
            np.empty(0, dtype=ENTRY).tofile(d / (mode + ".bin"))
        return dict(**row, verified=0, bootstrap_ordinal=-1, root_count=0)
    t = x["issue"][i] + x["service"][i]
    service = (x["service"][i] + period - 1) // period
    a = np.zeros(len(i), dtype=ENTRY)
    a["ordinal"] = i
    a["offset"] = published(x, i, consumer, desc["offset"], t)
    a["root"] = x["va"][i]
    a["target"] = x["value"][i].astype("i8") + a["offset"]
    a["service"] = service
    a["valid"] = (x["issue"][i] > 0) & (service > 0)
    a["target"][a["valid"] == 0] = 0
    a.tofile(d / "return.bin")
    first, origin, start = image(x, i, desc, csr)
    ok = i >= first
    root = a[ok].copy()
    root["offset"] = published(x, i, consumer, desc["offset"], x["commit"][i[ok]])
    root["service"] = estimate(service)[ok]
    for dist in DISTANCES:
        root["root"] = a["root"][ok] + dist * desc["stride"]
        k = (root["root"].astype("i8") - origin) // 8
        valid = (k >= 0) & (k < len(csr))
        root["valid"] = valid
        root["target"] = 0
        root["target"][valid] = start + 4 * csr[k[valid]] + root["offset"][valid]
        root.tofile(d / f"root_d{dist}.bin")
    print(w, desc["producer"], desc["consumer"], len(i), len(root), flush=True)
    return dict(**row, verified=len(i), bootstrap_ordinal=first, root_count=len(root))


def emit_task(item):
    return emit(*item)


def build(jobs):
    links = {tag: identify(tag) for tag in TASKS}
    write("links", list(links.values()))
    print(links, flush=True)
    tasks = [(w, links[program(w)]) for w in EARLY + LATER if program(w) in links]
    with ProcessPoolExecutor(jobs) as pool:
        write("images", list(pool.map(emit_task, tasks)))


class UseIndex:
    """Index every issue that can consume a line, including the second half of a split."""

    def __init__(self, x, consumer):
        targets = x["va"][x["pc"] == consumer] >> 6
        self.lo, self.hi = (int(targets.min()), int(targets.max())) if len(targets) else (0, 0)
        self.span = int(x["commit"][-1]) + 1
        assert (self.hi - self.lo + 1) * self.span < 2**64
        lines = x["va"] >> 6
        observed = x["issue"] > 0
        first = np.flatnonzero(observed & (lines >= self.lo) & (lines <= self.hi))
        last = np.flatnonzero(
            observed
            & (((x["va"] & 63) + x["bytes"]) > 64)
            & (lines + 1 >= self.lo)
            & (lines + 1 <= self.hi)
        )
        idx = np.r_[first, last]
        address = np.r_[lines[first], lines[last] + 1]
        keys = (address - self.lo) * self.span + x["issue"][idx]
        order = np.lexsort((idx, keys))
        self.keys = keys[order]
        self.ordinals = idx[order]

    def next_use(self, times, lines):
        # A simultaneous use prevents credit even if another target comes later.
        inside = np.flatnonzero((lines >= self.lo) & (lines <= self.hi))
        prefix = (lines[inside] - self.lo) * self.span
        pos = np.searchsorted(self.keys, prefix + times[inside])
        mask = np.flatnonzero(pos < len(self.keys))
        mask = mask[self.keys[pos[mask]] < prefix[mask] + self.span]
        return inside[mask], self.ordinals[pos[mask]]


def assess(w, desc, distances):
    x = loads(w)
    period = WINDOWS[w]["period"]
    horizon = FROZEN["horizon"] * period
    source = int(desc["producer"], 16)
    consumer = int(desc["consumer"], 16)
    earlier = w in EARLY
    cut = boundary(w) if earlier else 0
    use = UseIndex(x, consumer)
    gaps = (x["pc"] == consumer) & ((x["flags"] & 3) > 0) & (x["issue"] >= cut)
    assert np.all(((x["va"][gaps] & 63) + x["bytes"][gaps]) <= 64)
    base = {
        "window": w,
        "phase": "dev" if earlier else "later",
        "consumer": desc["consumer"],
        "gaps": int(gaps.sum()),
    }
    rows = []
    for distance in (0, *distances):
        filename = f"root_d{distance}.bin" if distance else "return.bin"
        rows_in = np.fromfile(DATA / w / filename, ENTRY)
        triggers = (
            x["commit"][rows_in["ordinal"]]
            if distance
            else (x["issue"][rows_in["ordinal"]] + x["service"][rows_in["ordinal"]])
        )
        keep = triggers >= cut
        obs = rows_in[keep]
        t = triggers[keep]
        valid = obs["valid"].astype(bool)
        i, j = use.next_use(t, obs["target"] >> 6)
        first = (
            (j > obs["ordinal"][i])
            & gaps[j]
            & (x["issue"][j] > t[i])
            & (x["issue"][j] <= t[i] + horizon)
            & valid[i]
        )
        i, j = i[first], j[first]
        # Require the predicted word to be this consumer's own dynamic pointer.
        exact = (
            (x["pc"][j - 1] == source)
            & (x["va"][j - 1] == obs["root"][i])
            & (x["va"][j] == obs["target"][i])
        )
        assert np.all(
            x["value"][j[exact] - 1].astype("i8") + obs["offset"][i[exact]]
            == obs["target"][i[exact]]
        )
        issue = x["issue"][j].astype("i8")
        deadline = (issue - x["service"][j].astype("i8")) // period
        at = (t[i].astype("i8") + period - 1) // period
        usable = x["service"][j] > 0

        def summary(sel, events=j):
            return len(np.unique(events[sel]))

        for latency in ["ewma", "128"] if distance else ["returned"]:
            # Lookup + frozen gate, translation and issuer handoff for a
            # direct value. A root request has its own earlier physical trip.
            root_cost = 0
            if distance:
                service = obs["service"][i].astype("i8") if latency == "ewma" else 128
                root_cost = 1 + 3 + 1 + service
            for transform in (2, 8, 16, 32):
                ready = at + 2 + FROZEN["gate"]["decision"] + root_cost + transform + 3 + 1
                timely = usable & (ready <= deadline)
                matched = np.unique(j[timely & exact])
                slack = deadline[exact & usable] - ready[exact & usable]
                lead = (issue[exact] - t[i[exact]].astype("i8")) / period
                rows.append(
                    dict(
                        **base,
                        distance=distance,
                        latency=latency,
                        transform=transform,
                        events=len(obs),
                        valid=int(valid.sum()),
                        distinct_root_lines=len(np.unique(obs["root"] >> 6)) if distance else 0,
                        first_use=len(np.unique(j)),
                        exact_target=summary(exact),
                        timely_line=summary(timely),
                        timely_exact=len(matched),
                        timely_ticks=int(x["stall"][matched].sum()),
                        lead_p50=float(np.median(lead)) if len(lead) else "",
                        slack_p50=float(np.median(slack)) if len(slack) else "",
                    )
                )
    print("assessed", w, flush=True)
    return rows


def score_task(args):
    return assess(*args)


def rank(rows):
    # Both timing screens and all transform costs are weighted equally.
    # These operating points are exploratory bounds, not issuer selections.
    scores = []
    for distance in DISTANCES:
        group = [r for r in rows if r["distance"] == distance]
        n = len({(r["latency"], r["transform"]) for r in group})
        scores.append(
            {
                "distance": distance,
                "mean_timely": sum(r["timely_exact"] for r in group) / n,
                "mean_ticks": sum(r["timely_ticks"] for r in group) / n,
                "selected": 0,
            }
        )
    winner = max(scores, key=lambda r: (r["mean_ticks"], r["mean_timely"], -r["distance"]))
    winner["selected"] = 1
    return scores, winner["distance"]


def measure(jobs):
    with (OUT / "root_links.csv").open() as f:
        links = {r["program"]: r for r in csv.DictReader(f)}
    with ProcessPoolExecutor(jobs) as pool:
        early = [(w, links[program(w)], DISTANCES) for w in EARLY if program(w) in links]
        dev = [r for group in pool.map(score_task, early) for r in group]
        write("dev", dev)
        scores, choice = rank(dev)
        write("distance", scores)
        print("selected", choice, flush=True)
        cases = [(w, links[program(w)], (choice,)) for w in LATER if program(w) in links]
        write("later", [r for group in pool.map(score_task, cases) for r in group])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--phase", choices=["all", "build", "measure"], default="all")
    args = p.parse_args()
    if args.phase != "measure":
        build(args.jobs)
    if args.phase != "build":
        measure(args.jobs)
