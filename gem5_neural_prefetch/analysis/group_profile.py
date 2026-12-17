"""Freeze a descriptive address partition on the earlier program windows only.

Labels live outside the simulator. Every later evaluation reads these same
ordinal groups, including conventional and ablated executions.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from group_trials import OUT, SEEDS, WORK, read, windows, write
from list_results import exact

NAMES = ("Fast", "A", "B", "Shared", "Unseen")
FEATURES = ("pc", "pc_offset", "pc_step", "pc_step_offset", "pc_step_line")
GROUPS = WORK / "slices"


def signals(ref):
    """Current page offset and signed line change from that PC's last load."""
    pc = np.ascontiguousarray(ref[:, 0])
    line = ref[:, 1] >> 6
    # The longest key adds an eight-bit step and six-bit offset to a PC.
    assert int(pc.max()).bit_length() + 14 <= 64
    order = pc.argsort(kind="stable")
    x = line[order].astype("i8")
    step = np.diff(x, prepend=x[0])
    mag = np.abs(step)
    bucket = np.frexp(mag.astype("f8"))[1].astype("u8")
    bucket[step < 0] += 64
    bucket[1:][pc[order[1:]] != pc[order[:-1]]] = 128
    bucket[0] = 128
    inverse = np.empty(len(pc), dtype="u1")
    inverse[order] = bucket
    return pc, ref[:, 1] & 63, line & 63, inverse.astype("u8")


def key(features, kind):
    pc, offset, line, step = features
    if kind == "pc":
        return pc
    if kind == "pc_offset":
        return (pc << 6) | offset
    if kind == "pc_step":
        return (pc << 8) | step
    if kind == "pc_step_line":
        return (pc << 14) | (step << 6) | line
    assert kind == "pc_step_offset"
    return (pc << 14) | (step << 6) | offset


def labels(f, a, b):
    # Count a Slow rescue only for a real Fast gap in the fixed original miss cohort.
    y = np.full(len(f), 4, dtype="u1")
    original = (f & 32) > 0
    gap = original & np.isin(f & 3, [1, 2])
    y[original & ((f & 3) == 0)] = 0
    y[gap & (a == 0) & (b != 0)] = 1
    y[gap & (a != 0) & (b == 0)] = 2
    y[gap & (a == 0) & (b == 0)] = 3
    return y


def fit(k, y):
    valid = y < 4
    ids, index = np.unique(k[valid], return_inverse=True)
    mass = np.bincount(4 * index.reshape(-1) + y[valid], minlength=4 * len(ids)).reshape(-1, 4)
    tag = mass.argmax(1).astype("u1")
    tag[(mass == mass.max(axis=1, keepdims=True)).sum(axis=1) > 1] = 3
    return ids, tag, mass


def apply(model, k):
    ids, tag, _ = model
    idx = np.searchsorted(ids, k)
    out = np.full(len(k), 4, dtype="u1")
    if len(ids):
        ok = (idx < len(ids)) & (ids[np.minimum(idx, len(ids) - 1)] == k)
        out[ok] = tag[idx[ok]]
    return out


def window(w):
    early = w.split("__")[0] + "__o0"
    f = np.fromfile(DATA / (early + ".u8"), "u1")
    ref = source(early, len(f))
    obs = exact(read(OUT / "profile.csv"))
    y = labels(f, *(live(obs[a, str(SEEDS[0]), early], ref) for a in ("spatial", "linked")))
    vals = signals(ref)
    end = np.searchsorted(ref[:, 6], int(ref[0, 6]) + 3 * (int(ref[-1, 6]) - int(ref[0, 6])) // 4)
    assert 0 < end < len(y)
    check = []
    for kind in FEATURES:
        k = key(vals, kind)
        model = fit(k[:end], y[:end])
        mask = y[end:] < 4
        truth = y[end:][mask]
        pred = apply(model, k[end:][mask])
        mat = np.bincount(5 * truth + pred, minlength=20).reshape(4, 5)
        for i, name in enumerate(NAMES[:4]):
            check.append(
                dict(
                    window=early,
                    kind=kind,
                    keys=len(model[0]),
                    target=name,
                    examples=mat[i].sum(),
                    correct=mat[i, i],
                    **dict(zip(NAMES, mat[i], strict=True)),
                )
            )
    return check


def select(rows):
    ranking = []
    for kind in FEATURES:
        row = {"kind": kind}
        recalls = []
        for name in NAMES[:4]:
            group = [r for r in rows if r["kind"] == kind and r["target"] == name]
            hit, total = (
                sum(int(r["correct"]) for r in group),
                sum(int(r["examples"]) for r in group),
            )
            row[name] = hit / total if total else ""
            if total and name != "Shared":
                recalls.append(hit / total)
        row.update(recall=sum(recalls) / len(recalls), keys=sum(int(r["keys"]) for r in group))
        ranking.append(row)
    return sorted(ranking, key=lambda r: (-r["recall"], r["keys"], r["kind"]))


def assign(w):
    early = w.split("__")[0] + "__o0"
    f = np.fromfile(DATA / (early + ".u8"), "u1")
    ref = source(early, len(f))
    obs = exact(read(OUT / "profile.csv"))
    y = labels(f, *(live(obs[a, str(SEEDS[0]), early], ref) for a in ("spatial", "linked")))
    kind = json.loads((OUT / "profile_choice.json").read_text())["kind"]
    model = fit(key(signals(ref), kind), y)
    np.savez(GROUPS / (early + ".npz"), keys=model[0], group=model[1], mass=model[2])
    # No later outcome, miss bit or service observation enters the partition.
    n = (DATA / (w + ".u8")).stat().st_size
    later = source(w, n)
    groups = apply(model, key(signals(later), kind))
    groups.tofile(GROUPS / (w + ".u8"))
    return dict(
        window=w,
        early=early,
        kind=kind,
        keys=len(model[0]),
        loads=n,
        **dict(zip(NAMES, np.bincount(groups, minlength=len(NAMES)), strict=True)),
        labels_sha256=hashlib.sha256(groups).hexdigest(),
        model_sha256=hashlib.sha256(b"".join(v.tobytes() for v in model)).hexdigest(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    GROUPS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(window, windows()) for r in part]
        ranking = select(rows)
        write(OUT / "profile_validation.csv", rows)
        write(OUT / "profile_ranking.csv", ranking)
        print(ranking, flush=True)
        path = OUT / "profile_choice.json"
        body = json.dumps(ranking[0], indent=2) + "\n"
        if path.exists():
            assert body == path.read_text()
        else:
            path.write_text(body)
        write(OUT / "membership.csv", list(pool.map(assign, windows())))


if __name__ == "__main__":
    main()
