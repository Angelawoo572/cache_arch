"""Freeze thresholds on early out-of-fold scores, then test every later event."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from indicator_data import OUT, RAW, STUDY, fast_metrics, read, save, windows
from indicator_train import CFG, DEPLOY, kernel, later

POINTS = CFG["cutoffs"]
SERVICES = (128, -1)
GATES = (*DEPLOY, "all", "react", "recent")
SPECIAL = ("portable", "joint", "all", "react")


def infer(row, compact=False):
    w = row["window"]
    d = RAW / w
    fold = "_out_" + kernel(w)
    keys = {key: key + ("" if later(w) else fold) for key in DEPLOY}
    if compact:
        keys = {
            k: k + ("" if later(w) else fold)
            for k in ("lean", "lean_credit", "portable", "credit", "joint", "gap")
        }
    if later(w):
        keys["unseen"] = "portable" + fold
    counts = subprocess.check_output(
        [
            str(RAW / "infer"),
            str(d),
            str(RAW / "trees"),
            row["period"],
            str(STUDY / "raw/m11" / w),
            row["enable_tick"],
            *[k + "=" + v for k, v in keys.items()],
        ],
        text=True,
    )
    events, eligible, port = map(int, counts.split())
    checks = 0
    if later(w):
        audit = dict(
            zip([*keys, "lanes"], np.fromfile(d / "audit.bin", "u1").reshape(len(keys) + 1, -1))
        )
        for key, image in keys.items():

            def check(label, image=image):
                return np.fromfile(d / (image + "_" + label + ".check"), "u1").astype("i4")

            if key == "joint":
                q = (check("fixed") + check("observed") + 1) // 2
                lanes = np.clip(
                    (4 * check("lanes") + check("fixed") // 2) // np.maximum(1, check("fixed")),
                    1,
                    4,
                )
                assert np.array_equal(audit["lanes"], lanes)
            else:
                q = check(
                    "credit"
                    if key == "lean_credit"
                    else key
                    if key in ("gap", "name", "fixed", "observed", "credit", "stall")
                    else "blend"
                )
            assert np.array_equal(audit[key], q), key
            checks += len(q)
    print("verified", w, checks, flush=True)
    return {
        "window": w,
        "events": events,
        "eligible": eligible,
        "one_port": port,
        "checked_outputs": checks,
    }


def profiles(cutoffs):
    out = []

    def add(gate, q, width=4, delay=16, ii=4, queue=8):
        for service in SERVICES:
            adaptive = width == "adaptive"
            name = f"{gate}_t{q}_k{width}_d{delay}_i{ii}_q{queue}_s{service}"
            row = [
                name,
                gate + ".u8",
                q,
                delay,
                service,
                4 if adaptive else width,
                ii,
                queue,
                "lanes.u8" if adaptive else "-",
            ]
            out.append(" ".join(map(str, row)))

    if cutoffs is None:
        for key in GATES:
            for q in [1] if key in ("all", "react") else POINTS:
                add(key, q)
                if key in SPECIAL:
                    add(key, q, 1)
                if key == "joint":
                    add(key, q, "adaptive")
    else:
        for key in GATES:
            add(key, cutoffs[key, "4"])
            if key in SPECIAL:
                add(key, cutoffs[key, "1"], 1)
        for key, width in [("portable", 1), ("portable", 4), ("joint", "adaptive")]:
            q = cutoffs[key, str(width)]
            for t in POINTS:
                add(key, t, width)
            for delay in CFG["decision_cycles"]:
                add(key, q, width, delay)
            for ii in (1, 8, 16):
                add(key, q, width, ii=ii)
            for queue in (4, 16, 32):
                add(key, q, width, queue=queue)
            add(key + "_one", q, width)
            if key == "portable":
                add("unseen", q, width)
            if width == "adaptive":
                for k in CFG["issue_width"]:
                    add(key, q, k)
        # Hold the score and cutoff fixed to isolate the cost of wider reservations.
        for k in CFG["issue_width"]:
            add("portable", cutoffs["portable", "4"], k)
    return sorted(set(out), key=lambda row: row.split()[1])


def replay(task):
    row, lines, compact = task
    w = row["window"]
    d = RAW / w
    (d / "replay.txt").write_text("\n".join(lines) + "\n")
    meta = infer(row, compact)
    result = []
    guard = {}
    for r in read(d / "replay.csv"):
        record = {
            "window": w,
            "gate": r["scorefile"][:-3],
            "width": r["outputs"]
            if r["lane_file"] == "-"
            else ("bytap" if r["lane_file"] == "bytap.u8" else "adaptive"),
            "eligible": int(meta["eligible"]),
        }
        record.update(
            {
                k: int(v)
                for k, v in fast_metrics(r).items()
                if k not in ("scorefile", "lane_file", "name")
            }
        )
        assert record["events"] == int(meta["events"]) and record["gaps"] == int(row["gaps"])
        assert not record["lane_clipped"] and record["selected"] <= record["eligible"]
        assert (
            record["accepted"] + record["blocked_interval"] + record["blocked_queue"]
            == record["selected"]
        )
        signature = r["name"].rsplit("_s", 1)[0]
        counts = tuple(
            record[k]
            for k in ("selected", "accepted", "reserved", "blocked_queue", "blocked_interval")
        )
        assert guard.setdefault(signature, counts) == counts
        result.append(record)
    assert len(lines) == len(result) == 2 * len(guard)
    print("replayed", w, len(result), flush=True)
    return meta, result


KEY = ("gate", "width", "cutoff", "decision", "service", "outputs", "interval", "queue")


def aggregate(rows):
    table = {}
    for r in rows:
        key = tuple(r[k] for k in KEY)
        group = table.setdefault(key, dict(zip(KEY, key)))
        for k, v in r.items():
            if k in KEY or k == "window":
                continue
            if k == "peak_pending":
                group[k] = max(v, group.get(k, 0))
            else:
                group[k] = group.get(k, 0) + v
    return list(table.values())


def choose(rows):
    by = {}
    for r in rows:
        k = r["gate"], r["width"]
        by.setdefault(k, {}).setdefault(r["cutoff"], []).append(r)
    frozen = []
    for (gate, width), grid in by.items():

        def merit(q, grid=grid):
            a, b = grid[q]
            return (
                sum(t["packed_ticks"] / t["stall_ticks"] for t in (a, b)) * 0.5,
                -a["reserved"],
                q,
            )

        q = max(grid, key=merit)
        score, cost, _ = merit(q)
        frozen.append(
            {
                "gate": gate,
                "width": width,
                "cutoff": q,
                "mean_stall_share": score,
                "reserved": -cost,
            }
        )
    return frozen


def compact_profiles(cuts):
    rows = []
    for gate in ("all", "react", "portable", "joint", "gap", "credit", "lean", "lean_credit"):
        for width in ("1", "4", "bytap"):
            if cuts is None:
                if width != "bytap" and gate in SPECIAL:
                    continue
                qs = [1] if gate in ("all", "react") else POINTS
            else:
                qs = [cuts[gate, width]]
            for q in qs:
                configs = [(gate, 16)]
                if cuts and gate not in ("all", "react"):
                    configs.extend([(gate + "_one", 16), (gate + "_one", 8)])
                for key, delay in configs:
                    for service in SERVICES:
                        k = "4" if width == "bytap" else width
                        file = "bytap.u8" if width == "bytap" else "-"
                        rows.append(
                            f"{key}_{width}_{q}_{delay}_s{service} {key}.u8 {q} {delay} {service} {k} 4 8 {file}"
                        )
    return rows


def run_study(workers, compact=False):
    prefix = "compact_" if compact else ""
    with ThreadPoolExecutor(workers) as pool:
        meta = []
        cuts = None
        for held in (False, True):
            lines = compact_profiles(cuts) if compact else profiles(cuts)
            jobs = [(r, lines, compact) for r in windows() if later(r["window"]) == held]
            results = list(pool.map(replay, jobs))
            meta.extend(m for m, _ in results)
            rows = [r for _, g in results for r in g]
            sums = aggregate(rows)
            if not held:
                save(prefix + "calibration.csv", sums)
                frozen = choose(sums)
                if compact:
                    frozen.extend(
                        {
                            "gate": r["gate"],
                            "width": r["width"],
                            "cutoff": int(r["cutoff"]),
                            "mean_stall_share": r["mean_stall_share"],
                            "reserved": r["reserved"],
                        }
                        for r in read(OUT / "cutoffs.csv")
                        if r["gate"] in SPECIAL and r["width"] in ("1", "4")
                    )
                save(prefix + "cutoffs.csv", frozen)
                cuts = {(r["gate"], r["width"]): r["cutoff"] for r in frozen}
            else:
                save(prefix + "windows.csv", rows)
                save(prefix + "summary.csv", sums)
        save(prefix + "verify.csv", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run_study(args.jobs)
