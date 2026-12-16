"""Matched local address opportunities. The linked arm supplies labels only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from address_data import DATA, EARLY, EDGE, FROZEN, GAP, LATER, ROW, SEEDS
from address_history import META, NAMES, SCALE
from brain_coverage import DATA as FAST
from brain_coverage import source
from brain_overlap import live
from list_residual import eligible
from list_results import exact
from list_trials import RESULT, ROOT, read
from rebook import WORK as LOG

WORK = ROOT.parents[1] / "raw/brain/local_probe"
(BASE,) = [r for r in read(ROOT / "a/selected.csv") if int(r["seed"]) == SEEDS[0]]
BINS = int(BASE["bins"])
WIDTH = int(BASE["width"])


def candidates(line, ids, action):
    """The same executable first line per bin under the frozen behavior."""
    nz = np.flatnonzero(action)
    loc = np.searchsorted(nz, ids)[:, None] - np.arange(1, 5)
    recent = np.full(loc.shape, -1, dtype="i8")
    previous = nz[loc[loc >= 0]]
    recent[loc >= 0] = line[previous].astype("i8") + action[previous]
    delta = (1 + np.arange(BINS * WIDTH)).reshape(BINS, WIDTH)
    base = line[ids].astype("i8")[:, None, None]
    available = np.all((base + delta)[:, :, :, None] != recent[:, None, None, :], axis=3)
    available &= (base + delta >= 64) & (base + delta < (1 << 41))
    return np.min(np.where(available, delta, BINS * WIDTH + 1), axis=2)


def prepare(window, deadlines=None):
    d = LOG / window
    meta = np.memmap(DATA / window / "history_meta.bin", META, mode="r")
    ids = np.fromfile(d / "sample.u32", "<u4").astype("i8")
    rows = np.memmap(DATA / window / "rows.bin", ROW, mode="r")
    assert np.array_equal(rows["event"][ids], meta["event"][ids])
    scalars = np.memmap(DATA / window / "features.bin", "<i2", mode="r").reshape(
        len(meta), len(NAMES)
    )
    interval = NAMES.index("interval")
    age = (127 * scalars[ids, interval].astype("i4") + SCALE[interval] // 2) // SCALE[interval]
    x = np.fromfile(d / (BASE["shape"] + "_hist.x"), "i1").reshape(len(ids), -1, BINS + 3)[:, 0]
    if window in EARLY:
        assert np.array_equal(x, np.fromfile(d / (BASE["shape"] + ".x"), "i1").reshape(x.shape))
    x = np.column_stack((x, age)).astype("i1")
    action = np.fromfile(d / f"mlp{FROZEN['seed']}.i8", "i1")
    assert len(meta) == len(rows) == len(action)
    chosen = candidates(meta["line"], ids, action)
    part = np.full(len(ids), -1, dtype="i1")
    for j, name in enumerate(("train", "dev", "test")):
        if (name == "test") != (window in LATER):
            continue
        with np.load(d / (name + "_direct.npz")) as sample:
            i = int(sample["begin"])
            assert np.array_equal(ids[i : i + len(sample["ids"])], sample["ids"])
            part[i : i + len(sample["ids"])] = j
    assert np.all(part >= 0)
    ends = rows["end"][ids].astype("i8")
    start = np.where(ids > 0, rows["end"][ids - 1], 0).astype("i8")
    count = ends - start
    obs = np.repeat(np.arange(len(ids)), count)
    idx = np.repeat(start - np.cumsum(count) + count, count) + np.arange(len(obs))
    edges = np.memmap(DATA / window / "edges.bin", EDGE, mode="r")[idx]
    delta = edges["delta"].astype("i4")
    bins = (delta - 1) // WIDTH
    # A fresh Indicator plus the CNN and the same translation/handoff
    # allowance as the earlier commit replay. Queueing can only delay launch.
    gate = int((ROOT / "c/models" / f"full_{SEEDS[0]}.txt").read_text().splitlines()[1].split()[2])
    compute = rows["at"][ids] + 2 + gate + int(BASE["latency"]) + 1 + 3 + 1
    ready = np.maximum(rows["slot"][ids], compute)
    ok = (delta > 0) & (delta <= WIDTH * BINS) & (edges["deadline"] >= ready[obs])
    ok &= delta == chosen[obs, np.clip(bins, 0, BINS - 1)]
    edges, bins, obs = edges[ok], bins[ok], obs[ok]
    target = edges["id"] // 2
    gap = np.memmap(DATA / window / "gaps.bin", GAP, mode="r")
    archive = np.fromfile(FAST / f"{window}.u8", "u1")
    ref = source(window, len(archive))
    ordinal = np.flatnonzero(ref[:, 9] & 3)
    assert len(ordinal) == len(gap)
    demand = ordinal[target]
    assert np.all(
        (ref[demand, 1] >> 6) + (edges["id"] & 1)
        == meta["line"][ids[obs]] + edges["delta"].astype("u8")
    )
    # One exact line must satisfy the load. Omit multi-fragment residuals
    # rather than pretending that a single proposal supplied the other half.
    keep = gap["need"][target] == (1 << (edges["id"] & 1))
    obs, bins, target, demand, edges = [v[keep] for v in (obs, bins, target, demand, edges)]
    prior = (gap["observed"][target] & gap["need"][target]) == 0
    assert np.all(edges["flags"] & 1)
    assert not len(np.intersect1d(demand[part[obs] == 0], demand[part[obs] == 1]))
    if deadlines is not None:
        # The original extract drops only opportunities the existing CNN
        # already misses. Keep the remaining lead for slower scorers.
        slack = edges["deadline"].astype("i8") - compute[obs] + int(BASE["latency"])
        with np.load(WORK / (window + ".npz")) as orig:
            for name, value in (("obs", obs), ("bins", bins), ("demand", demand), ("x", x)):
                assert np.array_equal(orig[name], value)
            assert np.array_equal(orig["arrives"], slack >= int(BASE["latency"]) + 1)
        np.save(deadlines / (window + ".npy"), slack)
        return
    np.savez(
        WORK / (window + ".npz"),
        x=x,
        part=part,
        obs=obs,
        bins=bins,
        demand=demand,
        original=prior,
        onset=gap["onset"][target],
        available=chosen <= BINS * WIDTH,
        original_miss=(archive[demand] & 32) != 0,
        arrives=edges["deadline"] >= np.maximum(rows["slot"][ids[obs]], compute[obs] + 1),
        fast=archive[demand] & 3,
        n=len(archive),
    )
    print("Logged opportunities", window, len(ids), len(obs), flush=True)


def attach(index, window):
    """Read real paired B-only outcomes after computing every local feature."""
    with np.load(WORK / (window + ".npz")) as z:
        ref = source(window, int(z["n"]))
        is_early = window in EARLY
        for s in SEEDS:
            record = index["linked" if is_early else "toggle_a", str(s), window]
            linked = live(record, ref)[z["demand"]]
            mask = eligible(z["fast"], linked)
            np.save(WORK / (window + f"_{s}.npy"), mask)
    print("Checked paired loads", window, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "early", "later"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.stage == "features":
            list(pool.map(prepare, LATER + EARLY))
        else:
            early = args.stage == "early"
            index = exact(read(RESULT / ("labels.csv" if early else "later.csv")))
            list(pool.map(partial(attach, index), EARLY if early else LATER))


if __name__ == "__main__":
    main()
