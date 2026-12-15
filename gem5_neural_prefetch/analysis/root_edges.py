"""Export all eligible B requests separately from the offline first-use labels."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import DATA as ADDRESS
from address_data import EARLY, FROZEN, GAP, KEY, LATER, ROW, WINDOWS, boundary
from frozen_indicator import CACHE
from indicator_data import arrays
from root_probe import DATA, ENTRY, OUT, UseIndex, loads, program, write

REQUEST = np.dtype(
    [
        ("at", "<u4"),
        ("ordinal", "<u4"),
        ("root", "<u8"),
        ("target", "<u8"),
        ("ewma", "<u4"),
        ("gate", "<u4"),
    ]
)
ANSWER = np.dtype([("id", "<u4"), ("deadline", "<u4")])
NONE = np.iinfo(np.uint32).max


def cycles(ticks, period, base):
    return (ticks + period - 1) // period - base


def accepted(w, x, period, base):
    # rows.bin contains only C events admitted on the original frozen calendar.
    rows = np.fromfile(ADDRESS / w / "rows.bin", ROW)
    anchors = arrays(w)
    c = anchors[rows["event"]]
    assert (c["tap"] == 0).all()
    assert np.array_equal(x["commit"][c["ordinal"]], c["tick"])
    assert np.array_equal(cycles(c["tick"], period, base), rows["at"])
    mask = np.zeros(len(x), bool)
    mask[c["ordinal"]] = True
    assert mask.sum() == len(c)
    gate = np.fromfile(CACHE / KEY / w / "gate.u8", "u1")
    assert np.array_equal(mask, gate[anchors["tap"] == 0] == 7)
    return mask


def requests(rows, x, gate, distance, period, enable):
    q = rows["ordinal"]
    if distance:
        times = x["commit"][q]
        take = times >= enable  # An out-of-image payload must still cost a root read.
    else:
        times = x["issue"][q] + x["service"][q]
        take = (times >= enable) & (rows["valid"] != 0)
    idx = np.flatnonzero(take)
    idx = idx[np.lexsort((q[idx], times[idx]))]
    rows, t = rows[idx], times[idx]
    req = np.zeros(len(rows), REQUEST)
    base = enable // period // 16 * 16
    at = cycles(t, period, base)
    assert (at < NONE).all()
    req["at"] = at
    req["ordinal"] = rows["ordinal"]
    req["root"] = rows["root"]
    # In root mode this is response data. The scheduler may read it only on return.
    req["target"] = np.where(rows["valid"], rows["target"], 0)
    if distance:
        req["ewma"] = rows["service"]
        req["gate"] = gate[rows["ordinal"]]
    return req, t


def answers(req, t, x, use, gaps, producer, consumer, period, base, horizon):
    lab = np.zeros(len(req), ANSWER)
    lab["id"] = NONE
    i, j = use.next_use(t, req["target"] >> 6)
    keep = (
        (req["target"][i] != 0)
        & (j > req["ordinal"][i])
        & (x["pc"][j] == consumer)
        & ((x["flags"][j] & 3) != 0)
        & (x["issue"][j] > t[i])
        & (x["issue"][j] <= t[i] + horizon * period)
        & (x["va"][j] == req["target"][i])
    )
    i, j = i[keep], j[keep]
    ok = (x["pc"][j - 1] == producer) & (x["va"][j - 1] == req["root"][i])
    i, j = i[ok], j[ok]
    ids = np.searchsorted(gaps, j)
    assert np.array_equal(gaps[ids], j)
    assert (2 * ids < NONE).all()
    lab["id"][i] = 2 * ids
    due = (x["issue"][j].astype("i8") - x["service"][j].astype("i8")) // period - base
    lab["deadline"][i] = np.where((due > 0) & (x["service"][j] != 0), due, 0)
    return lab


def verify(w, d, req, lab, t, cut, ref):
    # Replay at transform=8 without calendar constraints to compare the two exports.
    ready = req["at"].astype("u8") + 2 + FROZEN["gate"]["decision"] + 8 + 3 + 1
    if d:
        ready += 1 + 3 + 1 + req["ewma"]
    known = lab["id"] != NONE
    eligible = known & (t >= cut)
    ids = lab["id"][eligible & (ready <= lab["deadline"])]
    exact = len(np.unique(lab["id"][eligible]))
    timely = len(np.unique(ids))
    assert timely == ref["timely_exact"], (w, d, timely, ref)
    assert exact == ref["exact_target"], (w, d, exact, ref)
    return {
        "window": w,
        "distance": d,
        "triggers": len(req),
        "gate": int(req["gate"].sum()),
        "missing_payload": int((req["target"] == 0).sum()),
        "labeled": int(known.sum()),
        "phase": "dev" if w in EARLY else "later",
        "exact_target": exact,
        "reference_exact": ref["exact_target"],
        "timely_exact": timely,
        "reference_timely": ref["timely_exact"],
    }


def export(task):
    w, distance, link, reference = task
    directory = DATA / w
    directory.mkdir(exist_ok=True, parents=True)
    if link:
        x = loads(w)
        period, enable = WINDOWS[w]["period"], WINDOWS[w]["enable_tick"]
        base = enable // period // 16 * 16
        gate = accepted(w, x, period, base)
        producer, consumer = int(link["producer"], 16), int(link["consumer"], 16)
        use = UseIndex(x, consumer)
        gaps = np.flatnonzero(x["flags"] & 3)
        g = np.fromfile(ADDRESS / w / "gaps.bin", GAP)
        assert np.array_equal(g["ticks"], x["stall"][gaps])
        cut = boundary(w) if w in EARLY else 0
    rows = []
    for d in (0, distance):
        if link:
            path = directory / (f"root_d{d}.bin" if d else "return.bin")
            req, t = requests(np.fromfile(path, ENTRY), x, gate, d, period, enable)
            lab = answers(req, t, x, use, gaps, producer, consumer, period, base, FROZEN["horizon"])
            assert (g["need"][lab["id"][lab["id"] != NONE] // 2] == 1).all()
            rows.append(verify(w, d, req, lab, t, cut, reference[d]))
        else:
            req, lab = np.empty(0, REQUEST), np.empty(0, ANSWER)
        req.tofile(directory / f"requests_{d}.bin")
        lab.tofile(directory / f"answers_{d}.bin")
    print(w, "ready", flush=True)
    return rows


def read(name):
    with (OUT / f"root_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main(jobs):
    (distance,) = (int(r["distance"]) for r in read("distance") if int(r["selected"]))
    links = {r["program"]: r for r in read("links")}
    ref = {w: {} for w in EARLY + LATER}
    for row in read("dev") + read("later"):
        if int(row["transform"]) == 8 and row["latency"] in ("returned", "ewma"):
            ref[row["window"]][int(row["distance"])] = {
                k: int(row[k]) for k in ("timely_exact", "exact_target")
            }
    tasks = [(w, distance, links.get(program(w)), ref[w]) for w in EARLY + LATER]
    with ProcessPoolExecutor(jobs) as pool:
        write("edges", [r for rows in pool.map(export, tasks) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    main(p.parse_args().jobs)
