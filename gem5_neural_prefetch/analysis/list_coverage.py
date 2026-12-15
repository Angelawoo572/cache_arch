"""Match private outcomes to Fast. Audit tagged ML uses separately at each level."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import brain_coverage as bc
import numpy as np

OUT = bc.OUT / "lists"


def marked(private, level, cohort):
    """Per-load tags are first-use observations, not interchangeable hit latencies."""
    if len(private) != len(level) or np.any(level > 15):
        raise ValueError("broken level sidecar")
    l2, l3 = level & 3, level >> 2
    # A late fragment takes priority on the same level, as in NpM9::onCommit.
    events = {
        "marked_l2": l2 == 1,
        "merged_l2": l2 >= 2,
        "marked_l3": l3 == 1,
        "merged_l3": l3 >= 2,
        "llc_with_private_timely": (l3 == 1) & (private == 0),
        "llc_with_private_late": (l3 == 1) & (private == 1),
        "llc_with_private_miss": (l3 == 1) & (private == 2),
        "llc_with_private_other": (l3 == 1) & (private == 3),
        "any_mark": (private == 0) | (l3 == 1),
    }
    return {
        prefix + key: int(np.count_nonzero(mask if prefix else mask & cohort))
        for key, mask in events.items()
        for prefix in ("", "all_")
    }


def compare(row, ref, archive, pcs, focus):
    root = bc.STUDY / row["run"] / "m5out"
    n = len(ref)
    if (root / "outcomes.bin").stat().st_size != n * bc.EVENT.itemsize or (
        root / "ml_levels.bin"
    ).stat().st_size != n:
        raise ValueError(f"{root} incomplete committed stream")
    streams = np.memmap(root / "outcomes.bin", dtype=bc.EVENT, mode="r")
    side = np.memmap(root / "ml_levels.bin", dtype="u1", mode="r")
    mat = np.zeros((len(pcs), 2, 4, 4), dtype=np.int64)
    level = {}
    per_pc = np.zeros((len(pcs), 2), dtype=np.int64)
    for lo in range(0, n, 524288):
        sl = slice(lo, lo + 524288)
        mat += bc.join(ref[sl], archive[sl], streams[sl], pcs, lo)
        original = (archive[sl] & 32) != 0
        for k, v in marked(streams[sl]["outcome"], side[sl], original).items():
            level[k] = level.get(k, 0) + v
        for j in range(2):
            ok = original & (((side[sl] >> (2 * j)) & 3) == 1)
            per_pc[:, j] += np.bincount(np.searchsorted(pcs, ref[sl, 0][ok]), minlength=len(pcs))
    for j in (2, 3):
        for key, counter in (("marked", "hits"), ("merged", "late")):
            if level[f"all_{key}_l{j}"] != int(row[f"ml_committed_{counter}_l{j}"]):
                raise ValueError(f"{root} disagreement in {key} at L{j}")
    ident = {k: row[k] for k in ("window", "arm", "seed")}
    overall = {**ident, **bc.summary(mat.sum(axis=0)), **level}
    # Include both consumers from the independent fan-out study even if they
    # are no longer among the ten largest remaining problems.
    all_sites = [
        {
            **ident,
            "pc": hex(int(pc)),
            **bc.metrics(m[1]),
            "marked_l2": int(p[0]),
            "marked_l3": int(p[1]),
        }
        for pc, m, p in zip(pcs, mat, per_pc, strict=True)
    ]
    keep = focus.copy()
    for k in ("gained", "lost", "residual_now", "marked_l3"):
        keep.update(r["pc"] for r in sorted(all_sites, key=lambda x: -x[k])[:10] if r[k])
    return overall, [r for r in all_sites if r["pc"] in keep]


def group(rows, w):
    (audit,) = [r for r in bc.rows(bc.OUT / "coverage_audit.csv") if r["window"] == w]
    if int(audit["all_changed"]):
        raise ValueError("requires an exact archived Fast match")
    n = int(audit["loads"])
    ref = bc.source(w, n)
    archived = np.fromfile(bc.DATA / f"{w}.u8", "u1")
    if len(archived) != n:
        raise ValueError("incorrect reference count")
    pcs = np.unique(ref[:, 0])
    focus = {r["consumer_pc"] for r in bc.rows(bc.OUT / "fanout/site.csv") if r["window"] == w}
    result = []
    for row in rows:
        if row["window"] == w:
            summary, detail = compare(row, ref, archived, pcs, focus)
            for k in (
                "reference_timely",
                "reference_late",
                "reference_miss",
                "reference_other",
                "original_misses",
            ):
                if summary[k] != int(audit[k]):
                    raise ValueError(f"{w} reference mismatch in {k}")
            result.append((summary, detail))
    print(w, len(result), n, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=OUT / "later.csv")
    args = parser.parse_args()
    runs = bc.rows(args.manifest)
    by_window = sorted({r["window"] for r in runs})
    data, detail = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for group_rows in pool.map(partial(group, runs), by_window):
            for summary, pcs in group_rows:
                data.append(summary)
                detail.extend(pcs)
    prefix = "" if args.manifest.stem == "later" else args.manifest.stem + "_"
    bc.write(OUT / (prefix + "coverage.csv"), data)
    bc.write(OUT / (prefix + "sites.csv"), detail)


if __name__ == "__main__":
    main()
