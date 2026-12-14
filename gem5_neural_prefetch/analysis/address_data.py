"""Join labels to admitted commit positions only after causal state is built."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from frozen_indicator import RAW, load
from indicator_data import arrays
from neural_data import CFG

ROOT = Path(__file__).resolve().parents[1]
DATA = RAW / "address"
OUT = ROOT / "measurement/address"
FROZEN, KEY = load()
WINDOWS = {r["window"]: r for r in FROZEN["windows"]}
EARLY = [w for w in WINDOWS if w.endswith("__o0")]
LATER = [w for w in WINDOWS if w not in EARLY]
ROW = np.dtype([(k, "<u4") for k in ["event", "slot", "at", "end"]])
EDGE = np.dtype(
    [
        ("id", "<u4"),
        ("delta", "<i2"),
        ("flags", "u1"),
        ("spare", "u1"),
        ("deadline", "<u4"),
        ("issue", "<u4"),
    ]
)
GAP = np.dtype(
    [
        ("ticks", "<u8"),
        ("need", "u1"),
        ("observed", "u1"),
        ("fixed", "u1"),
        ("d32", "u1"),
        ("onset", "u1"),
        ("pad", "V3"),
    ]
)
DELTA = np.r_[1:65, -1:-65:-1].astype("i2")
SEEDS = CFG["replicas"]
LABELS = ["access", "gap", "nearest", "set", "credit", "stall", "dual", "first"]
CAP = 4096


def write(name, records):
    records = list(records)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w") as f:
        wr = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        wr.writeheader()
        wr.writerows(records)


def code(d):
    return (np.abs(d) - 1 + 64 * (d < 0)).astype(np.int32)


def boundary(w):
    ids = np.fromfile(RAW / "m12" / w / "sample.bin", "<u4")
    return int(arrays(w)["tick"][ids[int(len(ids) * CFG["train_fraction"])]])


def labels(w):
    d = DATA / w
    r = np.fromfile(d / "rows.bin", ROW)
    e = np.fromfile(d / "edges.bin", EDGE)
    g = np.fromfile(d / "gaps.bin", GAP)
    a = np.repeat(np.arange(len(r), dtype="i"), np.diff(r["end"], prepend=0).astype("i"))
    assert len(a) == len(e) and (np.abs(e["delta"]) <= 64).all() and (e["delta"] != 0).all()
    return r, e, g, a


def target_edges(label, e, g, a, keep):
    # All credit denominators are computed within the split before sampling.
    take = keep[a]
    obs = (e["flags"] & 1) != 0
    fixed = (e["flags"] & 2) != 0
    take &= obs | fixed if label == "dual" else obs
    b = a[take]
    z = e[take]
    d = code(z["delta"])
    v = np.ones(len(b), dtype="f")
    if label == "nearest":
        order = np.lexsort((z["id"], z["issue"], b))
        idx = order[np.flatnonzero(np.diff(b[order], prepend=-1))]
        b, d, v = b[idx], d[idx], v[idx]
    if label in ("credit", "stall", "dual", "first"):
        # Divide one unit by all opportunities to deliver this fragment.
        keys = z["id"]
        if label == "dual":
            v.fill(0)
            for rule in (obs, fixed):
                use = rule[take]
                k = keys[use]
                v[use] += 0.5 / np.bincount(k)[k]
        elif label == "first":
            idx = np.unique(keys, return_index=True)[1]
            b, d, v = b[idx], d[idx], v[idx]
        else:
            v /= np.bincount(keys)[keys]
            if label == "stall":
                v *= np.log2(2 + g["ticks"][keys // 2].astype("f"))
    return b, d, v


def sample(w):
    from address_history import SCALE, SEQ_SCALE, read_history

    meta, x, h = read_history(w)
    r, e, g, a = labels(w)
    assert np.array_equal(meta["event"], r["event"])
    tick = meta["tick"]
    next_d = np.fromfile(DATA / w / "next.bin", "<i2").reshape(-1, 2)
    assert len(next_d) == len(r)
    stop = int(arrays(w)["tick"][-1])
    span = WINDOWS[w]["period"] * FROZEN["horizon"]
    bounds = (
        {"test": tick + span < stop}
        if w in LATER
        else {
            "train": tick + span < boundary(w),
            "dev": (tick >= boundary(w)) & (tick + span < stop),
        }
    )
    records = []
    for split, keep in bounds.items():
        for lab in LABELS if split == "train" else ["credit"]:
            if lab in ("access", "gap"):
                n = next_d[:, int(lab == "gap")]
                b = np.flatnonzero(keep & (n != 0))
                d = code(n[b])
                v = np.ones(len(b), "f")
            else:
                b, d, v = target_edges(lab, e, g, a, keep)
            ids = np.unique(b)
            rng = np.random.default_rng(
                np.random.SeedSequence([CFG["seed"], list(WINDOWS).index(w)])
            )
            sub = np.sort(rng.choice(ids, min(CAP, len(ids)), replace=False))
            lookup = np.full(len(r), -1, "i")
            lookup[sub] = np.arange(len(sub))
            use = lookup[b] >= 0
            y = np.zeros((len(sub), len(DELTA)), "f")
            np.add.at(y, (lookup[b[use]], d[use]), v[use])
            np.savez(
                DATA / w / (split + "_" + lab + ".npz"),
                ids=sub,
                x=x[sub].astype("f") / SCALE,
                seq=h[sub].astype("f") / SEQ_SCALE,
                y=y,
            )
            records.append(
                {
                    "window": w,
                    "split": split,
                    "label": lab,
                    "events": keep.sum(),
                    "positive": len(ids),
                    "edges": len(b),
                    "sample": len(sub),
                    "multi": (np.bincount(b) > 1).sum(),
                }
            )
        obs = keep[a] & ((e["flags"] & 1) != 0)
        z = e[obs]
        k = z["id"]
        unique = np.bincount(k)
        count = np.bincount(code(z["delta"]), minlength=len(DELTA))
        credit = np.bincount(code(z["delta"]), weights=1 / unique[k], minlength=len(DELTA))
        for col, row in enumerate(records):
            if row["split"] == split and row["label"] == "credit":
                row.update(unique_fragments=len(np.unique(k)))
        np.savez(DATA / w / (split + "_dist.npz"), count=count, credit=credit)
    print(w, [(s["split"], s["positive"]) for s in records if s["label"] == "credit"], flush=True)
    return records


def samples(split, label="credit", omit=None):
    groups = [w for w in (LATER if split == "test" else EARLY) if w.split("_")[1] != omit]
    parts = {k: [] for k in ("x", "seq", "y", "window")}
    for w in groups:
        with np.load(DATA / w / (split + "_" + label + ".npz")) as d:
            for k in ("x", "seq", "y"):
                parts[k].append(d[k])
            parts["window"].append(np.repeat(w, len(d["x"])))
    return {k: np.concatenate(v) for k, v in parts.items()}


def main():
    with ThreadPoolExecutor(5) as pool:
        result = [
            dict(r, unique_fragments=r.get("unique_fragments", ""))
            for batch in pool.map(sample, WINDOWS)
            for r in batch
        ]
    write("samples", result)
    dist = []
    for w in WINDOWS:
        for split in ["test"] if w in LATER else ["train", "dev"]:
            z = np.load(DATA / w / (split + "_dist.npz"))
            for i, delta in enumerate(DELTA):
                dist.append(
                    {
                        "window": w,
                        "split": split,
                        "delta": delta,
                        "pairs": z["count"][i],
                        "credit": z["credit"][i],
                    }
                )
    write("distance", dist)
    for name, sets in [("temporal", ["train", "dev"]), ("temporal_test", ["test"])]:
        np.savez(
            DATA / (name + ".npz"),
            **{k + "_" + s: v for s in sets for k, v in samples(s).items() if k != "window"},
        )


if __name__ == "__main__":
    main()
