"""Pair scaled consumer offers before sampling a producer decision.

An ordinal names a retired load within one window. Only the two route::Vector
rows and their validity bits are inputs. Future target ordinals, slack and Fast
ROB measurements are offline supervision. They never enter the encoder.
"""

import argparse

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from route_field_data import EARLY, FROZEN, LATER, LEADS, ROW, SEEDS
from route_field_data import RAW as FIELDS
from route_trials import OUT as ROUTING
from route_trials import ROOT, STUDY, WORK, read, write

RAW = WORK.parent / "dual"
OUT = ROOT / "dual"
(BASE,) = {int(r["child_delay"]) for r in read(ROUTING / "examples.csv")}
MISSING = np.iinfo("i4").min
LABELS = ("fast", "residual")


def dataset(split):
    """Return the packed arrays. Target IDs remain local to each window."""
    with np.load(RAW / f"{split}.npz") as archive:
        return dict(archive)


def paired(rows):
    """Locate the two offers of one query without inspecting their outcomes."""
    ordinal, lane = rows["ordinal"], rows["lane"]
    assert np.all((lane == 1) | (lane == 2))
    assert np.all(rows["x"][:, 6] > 0) and np.all(rows["stride"] != 0)
    assert np.all(ordinal[1:] >= ordinal[:-1])
    same = ordinal[1:] == ordinal[:-1]
    assert np.all(~same | ((lane[:-1] == 1) & (lane[1:] == 2)))
    left = np.flatnonzero(lane == 1)
    # The field logger emits scaled edges only. Never relabel a surviving
    # secondary as a primary or infer a second offer from fanout alone.
    has_next = np.r_[same, False]
    right = np.where(has_next[left], left + 1, -1)
    present = right >= 0
    a, b = left[present], right[present]
    for name in ("width", "stride", "offset", "fanout", "split"):
        assert np.array_equal(rows[name][a], rows[name][b])
    assert np.all(rows["fanout"][a] == 2)
    assert np.array_equal(rows["x"][a, :5], rows["x"][b, :5])
    return np.column_stack((left, right))


def sample(rows, pairs, split, index, cap):
    subset = rows["split"][pairs[:, 0]] == min(split, 1)
    choices = pairs[subset]
    rng = np.random.default_rng([SEEDS[0], index, split])
    uniform = rng.choice(len(choices), min(cap, len(choices)), replace=False)
    take = uniform
    if split == 0:
        # Train-only enrichment brings the number of positive roots up to
        # the earlier lead study's per-window cap without sampling twice.
        ok = (rows["y"]["fast_slack"] >= BASE).any(axis=1)
        positive = ok[choices[:, 0]] | ((choices[:, 1] >= 0) & ok[choices[:, 1]])
        missing = cap - int(positive[uniform].sum())
        positive[uniform] = False
        remaining = np.flatnonzero(positive)
        extra = rng.choice(remaining, min(missing, len(remaining)), replace=False)
        take = np.r_[uniform, extra]
    return choices[np.sort(take)], {
        "available": len(choices),
        "available_pairs": int((choices[:, 1] >= 0).sum()),
        "uniform": len(uniform),
        "extra": len(take) - len(uniform),
        "sampled": len(take),
    }


def pack(rows, selected, index, pending, lo, hi):
    """Join complete lanes to their own target IDs. Ordinal zero denotes no target."""
    mask = selected >= 0
    assert mask[:, 0].all()
    both = np.zeros(mask.shape, dtype=ROW)
    both["y"]["fast_slack"] = both["y"]["residual_slack"] = MISSING
    both[mask] = rows[selected[mask]]
    ordinal = both["ordinal"][:, 0]
    assert np.all((ordinal >= lo) & (ordinal < hi))
    assert np.all(ordinal[1:] > ordinal[:-1])
    assert np.all(~mask | (both["ordinal"] == ordinal[:, None]))
    data = {
        "x": both["x"].copy(),
        "mask": mask,
        "window": np.full(len(ordinal), index, "i4"),
        "ordinal": ordinal.copy(),
    }
    for label in LABELS:
        ids = both["y"][label].copy()
        slack = both["y"][label + "_slack"].copy()
        valid = ids != 0
        assert np.array_equal(valid, slack != MISSING)
        assert np.all(~valid | ((ids > ordinal[:, None, None]) & (ids < hi)))
        cycles = np.zeros_like(ids)
        cycles[valid] = pending[ids[valid]]
        data[label] = ids
        data[label + "_slack"] = slack
        data[label + "_pending"] = cycles
    return data


def summary(data, label, pending):
    ids = data[label]
    eligible = (ids != 0) & (data[label + "_slack"] >= BASE)
    seen = np.unique(ids[eligible])
    both = eligible.any(axis=2).all(axis=1)
    together = eligible.all(axis=1).any(axis=1)
    return {
        "label": label,
        "sampled_pairs": int(data["mask"][:, 1].sum()),
        "eligible": int(eligible.any(axis=(1, 2)).sum()),
        "both_eligible": int(both.sum()),
        "common_lead": int(together.sum()),
        "different_leads": int((both & ~together).sum()),
        "targets": len(seen),
        "targets_pending": int(np.count_nonzero(pending[seen])),
        "pending_cycles": int(pending[seen].sum()),
    }


def window(i, w, run, meta, later, cap):
    n = int(run["load_commits"])
    assert n == int(meta["loads"]) == int(run["rob_loads"])
    assert int(meta["child_delay"]) == BASE
    fast = live(run, source(w, n))  # full PC and virtual-address identity check
    archived = np.fromfile(DATA / f"{w}.u8", "u1") & 3
    assert len(archived) == len(fast)
    shadow = np.fromfile(WORK / f"{w}.paired", "u1")
    assert len(shadow) == n
    rob = np.memmap(STUDY / run["run"] / "m5out/rob_head.bin", "<u4", "r").reshape(n, 8)
    pending = rob[:, 1].copy()
    assert int(pending.sum()) == int(run["rob_pending"])
    clock = np.memmap(WORK / f"{w}.clock", "<u4", "r").reshape(n, 3)[:, 0]
    boundary = int(meta["split_ordinal"])
    assert (boundary == 0) == later
    path = FIELDS / f"{w}.bin"
    rows = np.memmap(path, ROW, "r") if path.stat().st_size else np.empty(0, ROW)
    pairs = paired(rows)
    assert np.array_equal(rows["split"], rows["ordinal"] >= boundary)
    for split in (2,) if later else (0, 1):
        lo, hi = (0, boundary) if split == 0 else (boundary, n)
        chosen, counts = sample(rows, pairs, split, i, cap)
        data = pack(rows, chosen, i, pending, lo, hi)
        # Match the field labeler's full lookahead exclusion, even for a
        # negative example with no target ordinal to check against the split.
        end = clock[hi] if hi < n else clock[-1]
        assert np.all(clock[data["ordinal"]].astype("u8") + int(FROZEN["horizon"]) < end)
        records = []
        for label in LABELS:
            ids = data[label]
            hits = ids[ids != 0]
            assert np.isin(archived[hits], [1, 2]).all()
            if label == "residual":
                assert np.isin(shadow[hits], [1, 2]).all()
            records.append(
                dict(
                    window=w,
                    split=split,
                    base_delay=BASE,
                    **counts,
                    **summary(data, label, pending),
                    fast_outcome_differences=int((archived != fast).sum()),
                    target_outcome_differences=len(np.unique(hits[archived[hits] != fast[hits]])),
                )
            )
        print(
            w, split, counts["sampled"], "roots", records[0]["sampled_pairs"], "paired", flush=True
        )
        yield split, data, records


def prepare(later):
    RAW.mkdir(exist_ok=True, parents=True)
    phases = (2,) if later else (0, 1)
    runs = read(ROOT / "groups" / ("head.csv" if later else "early_rob.csv"))
    examples = read(ROUTING / ("joint_examples.csv" if later else "examples.csv"))
    cap = max(int(r["rows"]) for r in read(ROUTING / "sample.csv") if r["split"] == "1")
    parts, records = {s: [] for s in phases}, {s: [] for s in phases}
    for i, w in enumerate(LATER if later else EARLY):
        (run,) = [r for r in runs if r["arm"] == "fast" and r["window"] == w]
        meta = next(r for r in examples if r["window"] == w)
        for split, data, info in window(i, w, run, meta, later, cap):
            parts[split].append(data)
            records[split].extend(info)
    for split in phases:
        batch = parts[split]
        joined = {k: np.concatenate([data[k] for data in batch]) for k in batch[0]}
        assert joined["fast"].shape == (len(joined["ordinal"]), 2, len(LEADS))
        np.savez(RAW / f"{split}.npz", **joined)
        write(OUT / f"samples_{split}.csv", records[split])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--later", action="store_true")
    prepare(parser.parse_args().later)
