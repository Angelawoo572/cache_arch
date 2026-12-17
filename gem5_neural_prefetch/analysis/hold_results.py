"""Follow a delayed load from backend visibility to a consumer and to retirement."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from brain_results import group, means
from group_audit import check_by_window
from group_trials import STUDY, read, write
from hold_design import audit, stream
from hold_trials import CONTROL, OUT, REPLICA, keys
from list_results import exact
from trace_io import read_trace


def load_time(row):
    t = read_trace(STUDY / row["run"] / "m5out/demands.bin", "<u8")
    return t.reshape(-1, 2)[:, 0]


def consumers(row, base, pre, post, eligible, orig, now):
    # Fix downstream links on the unperturbed schedule. A link may change which
    # predecessor is latest even though the program and register names agree.
    p = pre[:, 4].astype("i8") - 1
    ids = np.flatnonzero((p >= 0) & eligible[p] & ~eligible)
    before = load_time(base)
    after = load_time(row)
    valid = np.ones(len(ids), bool)
    for times, h in ((before, orig), (after, now)):
        valid &= (times[ids] > 0) & (times[p[ids]] > 0) & ((h[p[ids], 3] & 7) == 7)
    ids = ids[valid]

    def relative(t, h):
        return (t[ids].astype("i8") - t[p[ids]].astype("i8")) / int(row["period"]) - h[p[ids], 0]

    delta = relative(after, now) - relative(before, orig)
    same = pre[ids, 4] == post[ids, 4]
    return {
        "consumer_links": len(ids),
        "direct": int((pre[ids, 5] == 1).sum()),
        "same_parent": int(same.sum()),
        "child_issue_delta": delta.sum(),
        "child_later": int((delta > 0).sum()),
        "child_earlier": int((delta < 0).sum()),
        "stable_delta": delta[same].sum(),
        "stable_later": int((delta[same] > 0).sum()),
        "stable_earlier": int((delta[same] < 0).sum()),
        "child_pending_delta": int(post[ids, 1].sum()) - int(pre[ids, 1].sum()),
    }


def request_changes(row, src):
    """A writeback delay can change later scheduling and prefetch opportunities."""
    out = {}
    for k in (
        "issued_btu",
        "issued_stride",
        "issued_spp",
        "used_btu",
        "late_btu",
        "issue_full",
        "dram_bytes",
    ):
        out["delta_" + k] = int(row[k]) - int(src[k])
    for path in ("local", "roots", "children"):
        k = "learned_" + path + "_sent"
        out["delta_" + path + "_sent"] = int(row.get(k) or 0) - int(src.get(k) or 0)
    if row["arm"] != CONTROL:
        assert out["delta_issued_btu"] == sum(
            out["delta_" + path + "_sent"] for path in ("local", "roots", "children")
        )
    return out


def observe(job):
    row, src = job
    stamp = audit(row)
    # Each intervention uses its own host’s undelayed observer as the baseline.
    assert src["case"] == "observe"
    assert src["arm"] == (CONTROL if row["case"] == "reverse" else row["model"])
    assert src["arm"] == row["arm"] and src["window"] == row["window"]
    stamp["observation_run"] = src["run"]
    pre = stream(src, "rob_head", 8)
    post = stream(row, "rob_head", 8)
    orig = stream(src, "hold", 4)
    now = stream(row, "hold", 4)
    targets = (now[:, 3] & 8) > 0
    got = (now[:, 3] & 16) > 0
    delta = lambda k: int(row[k]) - int(src[k])
    out = {k: row[k] for k in ("model", "case", "seed", "window")}
    for k in (
        "planned",
        "applied",
        "missed",
        "squashed",
        "pending",
        "squashed_released",
        "applied_cycles",
        "planned_cycles",
        "missed_cycles",
    ):
        out[k] = int(row["hold_" + k])
    out.update(
        baseline=float(src["cycles"]),
        changed=float(row["cycles"]),
        elapsed=float(row["cycles"]) - float(src["cycles"]),
    )
    for k in ("zero", "preissue", "pending", "returned", "nonload", "orphan", "commit_cycles"):
        out["delta_" + k] = delta("rob_" + k)
    out["other"] = out["elapsed"] - out["delta_zero"] - out["delta_commit_cycles"]
    assert (
        sum(out["delta_" + k] for k in ("preissue", "pending", "returned", "nonload", "orphan"))
        == out["delta_zero"]
    )
    assert out["planned"] == targets.sum()
    if not out["planned"]:
        assert out["elapsed"] == 0
    for col, k in enumerate(("preissue", "pending", "returned")):
        out["target_" + k] = int(post[targets, col].sum()) - int(pre[targets, col].sum())
    out["target_zero"] = sum(out["target_" + k] for k in ("preissue", "pending", "returned"))
    out["other_zero"] = out["delta_zero"] - out["target_zero"]
    # Keep the planned assignment for downstream links and head stalls.
    # Separate valid timed records from the subset receiving the full dose.
    assert not (got & ~targets).any()
    timed = targets & ((now[:, 3] & 7) == 7) & ((orig[:, 3] & 7) == 7)
    out["timed_planned"] = int(timed.sum())
    for col, k in enumerate(("data", "writeback")):
        for prefix, mask in (("target_", timed), ("applied_", got)):
            out[prefix + k] = int(now[mask, col].sum()) - int(orig[mask, col].sum())
    out.update(request_changes(row, src))
    out.update(consumers(row, src, pre, post, targets, orig, now))
    return stamp, out


def summarize(entries):
    for row in entries:
        row["scope"] = row.pop("window")
    cols = list(entries[0])[3:-1]
    suite = []
    for (a, k, s), rows in group(entries, "model", "case", "seed").items():
        suite.append(
            dict(model=a, case=k, seed=s, scope="all", **{m: sum(r[m] for r in rows) for m in cols})
        )
    entries.extend(suite)
    for r in entries:
        r["ipc_change"] = 100 * (r["baseline"] / r["changed"] - 1)
        r["elapsed_per_cycle"] = r["elapsed"] / r["applied_cycles"] if r["applied_cycles"] else ""
        r["child_per_link"] = (
            r["child_issue_delta"] / r["consumer_links"] if r["consumer_links"] else ""
        )
    measures = cols + ["ipc_change", "elapsed_per_cycle", "child_per_link"]
    write(OUT / "changes_by_seed.csv", entries)
    write(OUT / "changes.csv", list(means(entries, ["model", "case", "scope"], measures)))
    diffs = []
    for (model, seed, scope), batch in group(entries, "model", "seed", "scope").items():
        arms = {r["case"]: r for r in batch}
        for left, right in (
            ("restore", "reverse"),
            ("exposed", "hidden"),
            ("exposed_one", "hidden_one"),
        ):
            if left not in arms:
                continue
            a, b = arms[left], arms[right]
            r = {"model": model, "scope": scope, "seed": seed, "case": left + "_minus_" + right}
            if left != "restore":
                for k in ("planned_cycles", "planned", "baseline"):
                    assert a[k] == b[k]
            for k in cols:
                r[k] = a[k] - b[k]
            r["greater"] = int(r["elapsed"] > 0)
            diffs.append(r)
    write(OUT / "paired_by_seed.csv", diffs)
    write(OUT / "paired.csv", list(means(diffs, ["model", "scope", "case"], cols + ["greater"])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("pair", "confirm"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--summary-only", action="store_true")
    o = p.parse_args()
    if not o.summary_only:
        idx = exact(
            read(OUT / "observe.csv") + (read(OUT / "repeat.csv") if o.phase == "confirm" else [])
        )
        if REPLICA:
            for phase in ("observe", "repeat") if o.phase == "confirm" else ("observe",):
                for stamp in read(OUT / (phase + "_audit.csv")):
                    original = idx[stamp["arm"], stamp["seed"], stamp["window"]]
                    assert original["run"].endswith(stamp["manifest"][:16])
        data = read(OUT / (o.phase + ".csv"))
        expected = set(keys(o.phase))
        assert (
            len(data) == len(expected)
            and {(r["model"], int(r["seed"]), r["window"], r["case"]) for r in data} == expected
        )
        jobs = [
            (r, idx[r["arm"], "0" if r["arm"] == CONTROL else r["seed"], r["window"]]) for r in data
        ]
        with ProcessPoolExecutor(o.jobs) as pool:
            items = check_by_window(pool, observe, jobs, window=lambda job: job[0]["window"])
        write(OUT / (o.phase + "_audit.csv"), [x[0] for x in items])
        write(OUT / (o.phase + "_changes.csv"), [x[1] for x in items])
    batch = []
    phases = ("pair", "confirm") if o.phase == "confirm" else ("pair",)
    for phase in phases:
        rows = read(OUT / (phase + "_changes.csv"))
        expected = set(keys(phase))
        assert (
            len(rows) == len(expected)
            and {(r["model"], int(r["seed"]), r["window"], r["case"]) for r in rows} == expected
        )
        batch.extend(rows)
    for r in batch:
        for k in list(r)[4:]:
            r[k] = float(r[k])
    summarize(batch)


if __name__ == "__main__":
    main()
