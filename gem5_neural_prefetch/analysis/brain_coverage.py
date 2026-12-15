"""Join committed outcomes by ordinal and require exact PC and VA agreement."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from traversal_score import Snapshot, changes
from warning_extract import FAST, OLD, STUDY

OUT = STUDY / "measurement/brain"
DATA = STUDY / "raw/brain/coverage"
EVENT = np.dtype([("pc", "<u8"), ("va", "<u8"), ("outcome", "u1")])
assert EVENT.itemsize == 17


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, items):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
    tmp.replace(path)


def ledger():
    return {r["window"]: r for r in rows(STUDY / "measurement/triggers/extraction.csv")}


def source(w, n):
    path = STUDY / "raw/m11" / w / "load.bin"
    if path.stat().st_size != n * 80:
        raise ValueError(f"{w} invalid M11 load count")
    return np.memmap(path, mode="r", dtype="<u8", shape=(n, 10))


def references():
    return {
        f"{r['workload']}__o{r['offset']}": r
        for r in rows(STUDY / "measurement/traversal/results/windows.csv")
        if r["arm"] == FAST
    }


def reference(w, path, meta, ref):
    n = int(ref["loads"])
    a = source(w, n)
    if hashlib.sha256(a).hexdigest() != meta["load_sha256"]:
        raise ValueError(f"{w} M11 stream hash mismatch")
    original = (a[:, 9] & 32) != 0
    del a
    fast = Snapshot(OLD / f"{w}__{FAST}", FAST)
    if fast.n != n or fast.counts["v1_address_hash"] != meta["v1_address_hash"]:
        raise ValueError(f"{w} M9 alignment failed")
    chk = changes(original, fast.outcome, fast.outcome)
    for key in ("original_misses", "timely", "late", "miss", "other", "residual_now"):
        if chk[key] != int(ref[key]):
            raise ValueError(f"{w} {key} M9 mismatch")
    tmp = path.with_suffix(".part")
    (fast.outcome.astype("u1") | (original.astype("u1") << 5)).tofile(tmp)
    tmp.replace(path)
    print(w, n, chk["timely"], chk["late"], chk["miss"], flush=True)


def prepare():
    DATA.mkdir(exist_ok=True, parents=True)
    refs = references()
    for w, meta in ledger().items():
        path = DATA / f"{w}.u8"
        if not path.exists():
            reference(w, path, meta, refs[w])


def metrics(mat):
    """The same transition counts as traversal_score.changes on a 4 x 4 matrix."""
    before = mat.sum(axis=1)
    after = mat.sum(axis=0)
    count = int(before.sum())
    new = int(after[0] - mat[0, 0])
    lost = int(before[0] - mat[0, 0])
    residual = int(before[1] + before[2])
    covered = int(mat[1, 0] + mat[2, 0])
    again = int(mat[1:3, 1:3].sum())
    remain = int(after[1] + after[2])
    return {
        "count": count,
        "changed": count - int(np.trace(mat)),
        "reference_timely": int(before[0]),
        "reference_late": int(before[1]),
        "reference_miss": int(before[2]),
        "reference_other": int(before[3]),
        "timely": int(after[0]),
        "late": int(after[1]),
        "miss": int(after[2]),
        "other": int(after[3]),
        "gained": new,
        "lost": lost,
        "net": new - lost,
        "gained_from_residual": covered,
        "gained_from_other": new - covered,
        "reference_residual": residual,
        "residual_now": remain,
        "residual_persistent": again,
        "residual_new": remain - again,
        "residual_coverage": covered / residual if residual else "",
        "net_share": (new - lost) / count if count else "",
    }


def summary(two):
    original = metrics(two[1])
    total = metrics(two.sum(axis=0))
    return dict(
        loads=total.pop("count"),
        original_misses=original.pop("count"),
        **original,
        **{f"all_{name}": value for name, value in total.items()},
    )


def join(ref, before, event, pcs, lo=0):
    if len(event) != len(ref) or len(event) != len(before):
        raise ValueError("unequal committed-load counts")
    bad = (ref[:, 0] != event["pc"]) | (ref[:, 1] != event["va"])
    if bad.any():
        i = np.flatnonzero(bad)[0]
        raise ValueError(
            f"committed load {lo + i} expected PC {ref[i, 0]:#x} VA {ref[i, 1]:#x}, found PC {event['pc'][i]:#x} VA {event['va'][i]:#x}"
        )
    if np.any(event["outcome"] > 3):
        raise ValueError("unexpected outcome class")
    original = (ref[:, 9] & 32) != 0
    if not np.array_equal(original, (before & 32) != 0):
        raise ValueError("M11 cohort differs from cached reference")
    idx = np.searchsorted(pcs, ref[:, 0])
    code = idx * 32 + ((before & 32) >> 1) + 4 * (before & 3) + event["outcome"]
    return np.bincount(code, minlength=len(pcs) * 32).reshape(-1, 2, 4, 4)


def report(record, ref, before, pcs, top, reference, fast=None):
    path = STUDY / record["run"] / "m5out/outcomes.bin"
    if path.stat().st_size != len(ref) * EVENT.itemsize:
        raise ValueError(f"{path} partial or different load count")
    stream = np.memmap(path, mode="r", dtype=EVENT)
    mat = np.zeros((len(pcs), 2, 4, 4), dtype=np.int64)
    for lo in range(0, len(ref), 524288):
        sl = slice(lo, lo + 524288)
        mat += join(ref[sl], before[sl], stream[sl], pcs, lo)
        if fast is not None:
            # This byte becomes eligible only after PC and VA agree at every
            # ordinal in the chunk. The full stream must pass before scoring.
            fast[sl] = (before[sl] & 32) | stream["outcome"][sl]
    ident = {k: record[k] for k in ["window", "arm", "seed", "run"]}
    ident.update(reference=reference)
    overall = {**ident, **summary(mat.sum(axis=0))}
    detail = [dict(**ident, pc=hex(int(pc)), **summary(v)) for pc, v in zip(pcs, mat, strict=True)]
    # Report the union of the largest gains, losses and residuals. One PC may
    # belong to more than one list, but appears only once in this table.
    chosen = set()
    for key in ["gained", "lost", "residual_now", "all_gained", "all_lost", "all_residual_now"]:
        ranked = sorted(detail, key=lambda row: -row[key])
        for i, row in enumerate(ranked):
            row[key + "_rank"] = i + 1
            if i < top and row[key]:
                chosen.add(row["pc"])
    names = ("timely", "late", "miss", "other")
    original = mat[:, 1].sum(axis=0)
    total = mat.sum(axis=(0, 1))
    transitions = [
        dict(
            **ident,
            fast=src,
            observed=dst,
            original=int(original[i, j]),
            all_loads=int(total[i, j]),
        )
        for i, src in enumerate(names)
        for j, dst in enumerate(names)
    ]
    return overall, [r for r in detail if r["pc"] in chosen], transitions


def paired(w, runs, ref, archived, top, checks):
    pcs = np.unique(ref[:, 0])
    fast_rows = [r for r in runs if r["arm"] == "fast"]
    if len(fast_rows) != 1:
        raise ValueError(f"{w} requires exactly one instrumented Fast run")
    fast = fast_rows[0]
    live = np.empty_like(archived)
    audit = report(fast, ref, archived, pcs, top, "archived_fast", live)
    for key in ("timely", "late", "miss", "other"):
        if audit[0]["reference_" + key] != int(checks[key]):
            raise ValueError(f"{w} cached Fast {key} disagrees with M9")
    yield audit
    for record in runs:
        if record["arm"] != "fast":
            yield report(record, ref, live, pcs, top, "live_fast")


def score(manifest, top):
    groups = {}
    for row in rows(manifest):
        control = row["arm"] in {"fast", "step", "conventional"}
        if control and not (STUDY / row["run"] / "m5out/outcomes.bin").exists():
            continue
        groups.setdefault(row["window"], []).append(row)
    refs = references()
    windows, sites, transitions, audits = [], [], [], []
    for w, runs in groups.items():
        n = int(refs[w]["loads"])
        ref = source(w, n)
        archived = np.fromfile(DATA / f"{w}.u8", "u1")
        if len(archived) != n:
            raise ValueError(f"{w} cached Fast size mismatch")
        for result, detail, moves in paired(w, runs, ref, archived, top, refs[w]):
            windows.append(result)
            if result["arm"] == "fast":
                audits.append(result)
            sites.extend(detail)
            transitions.extend(moves)
            print(
                w,
                result["arm"],
                result["seed"],
                result["gained"],
                result["lost"],
                result["net"],
                result["all_changed"],
                flush=True,
            )
        write(OUT / "coverage.csv", windows)
        write(OUT / "coverage_audit.csv", audits)
        write(OUT / "coverage_transitions.csv", transitions)
        if sites:
            write(OUT / "coverage_pc.csv", sites)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--prepare", action="store_true", help="only extract the archived Fast reference"
    )
    cli.add_argument("--manifest", type=Path, default=OUT / "full.csv")
    cli.add_argument("--top", type=int, default=10)
    args = cli.parse_args()
    prepare()
    if not args.prepare:
        score(args.manifest, args.top)


if __name__ == "__main__":
    main()
