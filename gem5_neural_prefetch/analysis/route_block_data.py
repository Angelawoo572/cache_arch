"""Use the observed waits from different fixed producer leads as offline targets.

Each arm changed the entire execution. Its wait for a given interval is an
observation under that policy, never a marginal reward for one prefetch.
"""

import numpy as np
from brain_coverage import source
from brain_overlap import live
from route_field_data import EARLY, FROZEN, RAW, ROW, SEEDS
from route_lead import baseline, grid, name
from route_trials import OUT, STUDY, WORK, read, write

ROOT = RAW / "blocks"
RESULT = OUT / "blocks"
REF, SPACING = baseline()
ACTIONS = np.array(sorted({r["scaled"] for r in grid().values()}), "i4")
HORIZON = int(FROZEN["horizon"])
LENGTHS = (1, 4)


def anchors(clock, offers, lo, hi):
    """First primary in each nonempty time bucket, before any future outcome."""
    t = clock[offers]
    keep = np.flatnonzero((offers >= lo) & (offers < hi))
    bucket = t[keep] // HORIZON
    return keep[np.r_[True, bucket[1:] != bucket[:-1]]] if len(keep) else keep


def wait_after(prefix, clock, ids, length):
    # First decision is causal at this commit. Exclude the trigger's own
    # wait and compare the same *subsequent* dynamic loads in every execution.
    end = np.searchsorted(clock, clock[ids].astype("u8") + length * HORIZON)
    assert (end <= len(clock)).all()
    return prefix[end] - prefix[ids + 1]


def prepare():
    ROOT.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    refs = {(r["window"], r["arm"]): r for r in read(OUT / "lead_early.csv")}
    audit = {(r["window"], r["arm"]): r for r in read(OUT / "lead_early_audit.csv")}
    split = {r["window"]: int(r["split_ordinal"]) for r in read(OUT / "examples.csv")}
    records = []
    for i, w in enumerate(EARLY):
        clock = np.memmap(WORK / (w + ".clock"), "<u4", "r").reshape(-1, 3)[:, 0].copy()
        assert np.all(clock[1:] >= clock[:-1])
        ref = source(w, len(clock))
        path = RAW / (w + ".bin")
        rows = np.memmap(path, ROW, "r") if path.stat().st_size else np.empty(0, ROW)
        keep = np.flatnonzero(rows["lane"] == 1)
        ords = rows["ordinal"][keep]
        assert np.all(ords[1:] > ords[:-1])
        samples = []
        for part, (lo, hi) in enumerate([(0, split[w]), (split[w], len(clock))]):
            boundary = clock[hi] if hi < len(clock) else clock[-1]
            ids = anchors(clock, ords, lo, hi)
            ids = ids[clock[ords[ids]].astype("u8") + max(LENGTHS) * HORIZON < boundary]
            examples = rows[keep[ids]]
            assert np.all(examples["split"] == part)
            labels = np.zeros((len(ids), len(LENGTHS), len(ACTIONS)), "f8")
            samples.append((examples, labels))
        for j, d in enumerate(ACTIONS):
            key = w, name(d, SPACING)
            run = refs[key]
            assert run["seed"] == str(SEEDS[0]) and run["run"].endswith(audit[key]["manifest"][:16])
            live(run, ref)
            wait = np.memmap(STUDY / run["run"] / "m5out/head_wait.bin", "<u8", "r")
            assert len(wait) == len(ref) and int(wait.sum()) == int(run["load_wait_ticks"])
            prefix = np.empty(len(wait) + 1, "u8")
            prefix[0] = 0
            np.cumsum(wait, out=prefix[1:])
            for examples, labels in samples:
                for t, length in enumerate(LENGTHS):
                    labels[:, t, j] = wait_after(prefix, clock, examples["ordinal"], length) / int(
                        run["period"]
                    )
        for part, (examples, labels) in enumerate(samples):
            np.savez(ROOT / f"{i}_{part}.npz", x=examples, wait=labels)
            for t, length in enumerate(LENGTHS):
                wt = labels[:, t]
                records.append(
                    dict(
                        window=w,
                        part=part,
                        length=length,
                        rows=len(wt),
                        **{f"d{d}": v for d, v in zip(ACTIONS, wt.sum(0), strict=True)},
                        best_in_hindsight=wt.min(axis=1).sum(),
                    )
                )
        print(w, *(len(e) for e, _ in samples), flush=True)
    write(RESULT / "labels.csv", records)


if __name__ == "__main__":
    prepare()
