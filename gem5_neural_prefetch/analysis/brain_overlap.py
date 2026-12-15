"""Paired, per-load overlap of the D32 and joint supplements to Fast."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from brain_coverage import DATA, EVENT, OUT, STUDY, ledger, rows, source, write
from traversal_score import Snapshot
from warning_extract import OLD, TABLE

STORE = DATA / "d32"
NAMES = ("timely", "late", "miss", "other")
AUDIT = OUT / "overlap_audit.csv"


def metadata():
    controls = {r["window"]: r for r in rows(OUT / "control.csv") if r["arm"] == "conventional"}
    archive = {
        f"{r['workload']}__o{r['offset']}": r
        for r in rows(STUDY / "measurement/traversal/results/windows.csv")
        if r["arm"] == TABLE
    }
    later = {w: m for w, m in ledger().items() if not w.endswith("__o0")}
    if set(controls) != set(later):
        raise ValueError("D32 control windows differ from the later trace windows")
    for w, m in later.items():
        control = controls[w]
        old = archive[w]
        if (
            control["mode"] != TABLE
            or int(control["warmup"]) != 5000000
            or int(control["roi_insts"]) != 20000000
            or int(old["instructions"]) != 20000000
            or int(m["loads"]) != int(old["loads"])
            or int(m["period"]) != int(control["period"])
            or float(old["cycles"]) != float(control["cycles"])
            or float(old["ipc"]) != float(control["ipc"])
        ):
            raise ValueError(f"{w} archived and live D32 settings or performance differ")
        yield w, m, old, control


def verify_mask(flags, labels):
    if len(flags) != len(labels) or np.any(labels > 3):
        raise ValueError("invalid D32 stream")
    original = (flags & 32) != 0
    residual = (labels == 1) | (labels == 2)
    if not np.array_equal((flags & 16) != 0, original & residual):
        raise ValueError("D32 late or miss disagrees with bit 4 of the M11 stream")
    return original


def prepare_one(w, meta, old, control):
    ref = source(w, int(meta["loads"]))
    if hashlib.sha256(ref).hexdigest() != meta["load_sha256"]:
        raise ValueError(f"{w} packed trace hash mismatch")
    flags = ref[:, 9].astype("u1")
    del ref
    snap = Snapshot(OLD / f"{w}__{TABLE}", TABLE)
    if (
        snap.n != len(flags)
        or snap.counts["v1_address_hash"] != meta["v1_address_hash"]
        or snap.info["warmup_instructions"] != int(control["warmup"])
        or snap.info["measured_instructions"] != int(control["roi_insts"])
        or snap.period != int(control["period"])
        or snap.cycles != float(control["cycles"])
        or snap.ipc != float(control["ipc"])
    ):
        raise ValueError(f"{w} D32 snapshot failed validation")
    y = snap.outcome.astype("u1")
    original = verify_mask(flags, y)
    counts = {name: int(((y == i) & original).sum()) for i, name in enumerate(NAMES)}
    counts.update(original_misses=int(original.sum()), residual_now=counts["late"] + counts["miss"])
    if any(v != int(old[k]) for k, v in counts.items()) or counts["residual_now"] != int(
        meta["d32_gap"]
    ):
        raise ValueError(f"{w} archived D32 outcomes differ")
    path = STORE / f"{w}.u8"
    tmp = path.with_suffix(".part")
    y.tofile(tmp)
    tmp.replace(path)
    print(w, snap.n, counts["residual_now"], snap.ipc, flush=True)
    return dict(
        window=w,
        loads=snap.n,
        **counts,
        archive_cycles=snap.cycles,
        control_cycles=control["cycles"],
        archive_ipc=snap.ipc,
        control_ipc=control["ipc"],
        v1_address_hash=meta["v1_address_hash"],
        mask_mismatches=0,
        sha256=hashlib.sha256(y).hexdigest(),
    )


def prepare():
    STORE.mkdir(exist_ok=True, parents=True)
    checks = []
    for item in metadata():
        checks.append(prepare_one(*item))
        write(AUDIT, checks)


def live(record, ref):
    path = STUDY / record["run"] / "m5out/outcomes.bin"
    if path.stat().st_size != len(ref) * EVENT.itemsize:
        raise ValueError(f"{path} wrong outcome count")
    data = np.memmap(path, mode="r", dtype=EVENT)
    check_live(ref, data)
    return data["outcome"].copy()


def check_live(ref, data):
    if len(data) != len(ref):
        raise ValueError("unequal stream lengths")
    for start in range(0, len(ref), 524288):
        block = slice(start, start + 524288)
        events = data[block]
        bad = (events["pc"] != ref[block, 0]) | (events["va"] != ref[block, 1])
        if bad.any():
            raise ValueError(f"PC or VA changed at ordinal {start + int(np.argmax(bad))}")
        if (events["outcome"] > 3).any():
            raise ValueError("invalid live outcome")


def ratio(count, total):
    return count / total if total else ""


def metrics(mat):
    # Rows are D32 outcomes, columns joint. A hit in 'other' stays distinct.
    total = int(mat.sum())
    d32 = mat.sum(axis=1)
    joint = mat.sum(axis=0)
    counts = {
        "loads": total,
        "both_timely": int(mat[0, 0]),
        "joint_only": int(joint[0] - mat[0, 0]),
        "d32_only": int(d32[0] - mat[0, 0]),
        "both_residual": int(mat[1:3, 1:3].sum()),
    }
    counts["union_timely"] = counts["both_timely"] + counts["joint_only"] + counts["d32_only"]
    counts["neither_timely"] = total - counts["union_timely"]
    counts["union_share"] = ratio(counts["union_timely"], total)
    for arm, other, src, flipped in [("d32", "joint", d32, mat), ("joint", "d32", joint, mat.T)]:
        for i, name in enumerate(NAMES):
            counts[arm + "_" + name] = int(src[i])
        left = int(src[1] + src[2])
        recover = int(flipped[1:3, 0].sum())
        counts[arm + "_residual"] = left
        counts[other + "_rescues"] = recover
        counts[other + "_rescue_share"] = ratio(recover, left)
        counts[other + "_from_late"] = int(flipped[1, 0])
        counts[other + "_from_miss"] = int(flipped[2, 0])
        counts[other + "_miss_share"] = ratio(int(flipped[2, 0]), int(src[2]))
        counts[other + "_from_other"] = int(flipped[3, 0])
    return counts


def cohorts(counts):
    # Dimensions are membership of the NoPF miss cohort, Fast, D32, joint.
    return {
        "original": counts[1].sum(axis=0),
        "fast_residual": counts[1, 1:3].sum(axis=0),
        "all_loads": counts.sum(axis=(0, 1)),
    }


def identities(index, original, fast, d32):
    return ((index.astype(np.int32) * 2 + original) * 4 + fast) * 16 + 4 * d32


def histogram(prefix, joint, n):
    return np.bincount(prefix + joint, minlength=n * 128).reshape(n, 2, 4, 4, 4)


def window(w, runs, meta, audit):
    ref = source(w, int(meta["loads"]))
    if audit["window"] != w or audit["v1_address_hash"] != meta["v1_address_hash"]:
        raise ValueError(f"{w} different load stream")
    d32 = np.fromfile(STORE / f"{w}.u8", "u1")
    if hashlib.sha256(d32).hexdigest() != audit["sha256"]:
        raise ValueError(f"{w} D32 labels changed")
    original = verify_mask(ref[:, 9], d32)
    fast = [
        r for r in runs if r["arm"] == "fast" and (STUDY / r["run"] / "m5out/outcomes.bin").exists()
    ]
    if len(fast) != 1:
        raise ValueError(f"{w} needs exactly one logged Fast run")
    f = live(fast[0], ref)
    pcs, idx = np.unique(ref[:, 0], return_inverse=True)
    prefix = identities(idx, original, f, d32)
    del idx
    cubes = {}
    for record in runs:
        if record["arm"] != "joint":
            continue
        seed = record["seed"]
        if seed in cubes:
            raise ValueError(f"{w} repeated joint seed {seed}")
        joint = live(record, ref)
        cubes[seed] = histogram(prefix, joint, len(pcs))
    if not cubes:
        raise ValueError(f"{w} has no joint runs")
    return pcs, cubes


def average(matrices):
    # Compute rates on each seed's own denominator, then average across seeds.
    stats = [metrics(m) for m in matrices]
    mean = {}
    spreads = {}
    for key in stats[0]:
        values = [r[key] for r in stats if r[key] != ""]
        mean[key] = float(np.mean(values)) if values else ""
        if key in (
            "joint_rescues",
            "d32_rescues",
            "joint_rescue_share",
            "d32_rescue_share",
            "union_timely",
        ):
            spreads[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
    return dict(seeds=len(matrices), **mean, **spreads)


def top_pcs(w, pcs, cubes, top):
    records = []
    original = [v[:, 1].sum(axis=1) for v in cubes.values()]
    for i, pc in enumerate(pcs):
        mats = [mat[i] for mat in original]
        if mats[0].sum():
            records.append(dict(window=w, pc=hex(int(pc)), **average(mats)))
    keep = set()
    for key in ("joint_rescues", "d32_rescues", "both_residual"):
        for i, r in enumerate(sorted(records, key=lambda x: -x[key])):
            r[key + "_rank"] = i + 1
            if i < top and r[key] > 0:
                keep.add(r["pc"])
    return [r for r in records if r["pc"] in keep]


def score(manifest, top):
    jobs = rows(manifest)
    checks = {r["window"]: r for r in rows(AUDIT)}
    summary = {}
    pairs = []
    sites = []
    seedset = None
    for w, meta, old, control in metadata():
        audit = checks[w]
        if float(audit["archive_ipc"]) != float(control["ipc"]) or int(audit["mask_mismatches"]):
            raise ValueError(f"{w} failed D32 reference audit")
        pcs, cubes = window(w, [r for r in jobs if r["window"] == w], meta, audit)
        if seedset is None:
            seedset = set(cubes)
        if set(cubes) != seedset:
            raise ValueError(f"{w} unpaired seeds")
        sites.extend(top_pcs(w, pcs, cubes, top))
        for seed, cube in cubes.items():
            for name, mat in cohorts(cube.sum(axis=0)).items():
                counts = metrics(mat)
                if name == "original" and counts["d32_residual"] != int(old["residual_now"]):
                    raise ValueError(f"{w} changed D32 residual count")
                pairs.append(dict(window=w, seed=seed, cohort=name, **counts))
                if name == "original":
                    print(w, seed, counts["joint_rescues"], counts["d32_rescues"], flush=True)
                for group in [w, "all", "no_pr"]:
                    if group == "no_pr" and w.startswith("gap_pr_"):
                        continue
                    group_seeds = summary.setdefault((group, name), {})
                    group_seeds.setdefault(seed, np.zeros((4, 4), np.int64))[:] += mat
    combined = [
        dict(scope=scope, cohort=name, **average(list(group.values())))
        for (scope, name), group in summary.items()
    ]
    write(OUT / "overlap.csv", pairs)
    write(OUT / "overlap_summary.csv", combined)
    if sites:
        write(OUT / "overlap_pc.csv", sites)


def self_test():
    # Exercise every transition and make some cells nonuniform.
    rng = np.random.default_rng(811)
    key = np.repeat(np.arange(256, dtype=np.int32), rng.integers(1, 9, size=256))
    p = key // 128
    original = key % 128 >= 64
    fast = (key // 16 % 4).astype("u1")
    d32 = (key // 4 % 4).astype("u1")
    joint = (key % 4).astype("u1")
    flags = (original.astype("u1") << 5) | (16 * (original & np.isin(d32, [1, 2]))).astype("u1")
    assert np.array_equal(original, verify_mask(flags, d32))
    prefix = identities(p, original, fast, d32)
    by_pc = histogram(prefix, joint, 2)
    selections = [original, original & np.isin(fast, [1, 2]), np.ones(len(fast), bool)]
    for pc in (0, 1, None):
        part = np.ones(len(fast), bool) if pc is None else p == pc
        counts = by_pc.sum(axis=0) if pc is None else by_pc[pc]
        for mat, select in zip(cohorts(counts).values(), selections, strict=True):
            keep = part & select
            r = metrics(mat)
            assert r["loads"] == keep.sum()
            assert (
                r["both_residual"] == (keep & np.isin(joint, [1, 2]) & np.isin(d32, [1, 2])).sum()
            )
            assert r["union_timely"] == (keep & ((d32 == 0) | (joint == 0))).sum()
            for name, new, old in [("joint", joint, d32), ("d32", d32, joint)]:
                left = keep & np.isin(old, [1, 2])
                gain = left & (new == 0)
                assert r[name + "_rescues"] == gain.sum()
                assert r[name + "_rescue_share"] == gain.sum() / left.sum()
                assert r[name + "_from_miss"] == (gain & (old == 2)).sum()
                assert r[name + "_only"] == (keep & (old != 0) & (new == 0)).sum()
    assert metrics(np.zeros((4, 4), int))["d32_rescue_share"] == ""
    records = top_pcs("example", np.array([4, 8]), {"one": by_pc, "two": by_pc}, 2)
    assert len(records) == 2 and all(r["joint_rescues_sd"] == 0 for r in records)
    event = np.zeros(len(p), EVENT)
    ref = np.zeros((len(p), 10), "<u8")
    event["outcome"] = joint
    check_live(ref, event)
    for field in ("pc", "va", "outcome"):
        bad = event.copy()
        bad[field][9] = 79
        try:
            check_live(ref, bad)
        except ValueError:
            continue
        raise AssertionError(f"{field} mismatch accepted")
    try:
        verify_mask(flags ^ 16, d32)
    except ValueError:
        pass
    else:
        raise AssertionError("flipped residual flags accepted")
    print("All D32 and joint overlap checks passed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument(
        "--prepare", action="store_true", help="validate archived D32 and cache labels"
    )
    stage.add_argument("--self-test", action="store_true")
    cli.add_argument("--manifest", type=Path, default=OUT / "full.csv")
    cli.add_argument("--top", type=int, default=10)
    args = cli.parse_args()
    if args.self_test:
        self_test()
    elif args.prepare:
        prepare()
    else:
        score(args.manifest, args.top)


if __name__ == "__main__":
    main()
