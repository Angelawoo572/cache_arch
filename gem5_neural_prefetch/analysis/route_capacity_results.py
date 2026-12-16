"""Compare matched issue queues under two frozen producer policies."""

from math import ceil
from statistics import geometric_mean

from brain_results import change, group, means
from brain_storage import Q
from list_results import key
from route_capacity import choices, policies
from route_lead_results import REFERENCES, checked, paired
from route_position_results import contrast
from route_results import scopes
from route_trials import OUT, ROOT, read, write


def capacity_check(phase):
    early = phase.endswith("_early")
    design = choices(phase)
    runs, cov = checked(phase, design, early)
    old = {}
    for stage, parent in policies().items():
        refs, _ = checked(stage + ("_early" if early else ""), early=early)
        old.update({k: v for k, v in refs.items() if k[0] == parent})
    for (arm, seed, w), r in runs.items():
        rule = design[arm]
        ref = old[rule["parent"], seed, w]
        assert all(str(v) == r[k] for k, v in rule.items())
        assert int(r["max_queue"]) <= rule["packets"]
        assert r["load_commits"] == ref["load_commits"]
        if rule["packets"] == Q:
            for k in ("wait_sha256", "online_ticks", "dram_bytes", "counters"):
                assert r[k] == ref[k], (arm, seed, w, k)
    return runs, cov, old


def early_summary():
    runs, _, old = capacity_check("capacity_early")
    records = []
    for (arm,), rows in group(runs.values(), "arm").items():
        ref = [old[r["parent"], r["seed"], r["window"]] for r in rows]
        ratios = [float(r["ipc"]) / float(r["d32_ipc"]) for r in rows]
        records.append(
            {
                "arm": arm,
                "parent": rows[0]["parent"],
                "packets": rows[0]["packets"],
                "wins": sum(x > 1 for x in ratios),
                "ipc_vs_d32": 100 * (geometric_mean(ratios) - 1),
                "ipc_vs_original": change(rows, ref, "ipc"),
                "dram_vs_original": change(rows, ref, "dram_bytes_per_ki"),
                "issue_full": sum(int(r["issue_full"]) for r in rows),
                "max_queue": max(int(r["max_queue"]) for r in rows),
            }
        )
    write(OUT / "capacity_screen.csv", records)


def storage():
    rows = []
    for r in read(ROOT / "storage.csv"):
        if r["component"] != "packets" or r["selected"] != "1":
            continue
        assert int(r["entries"]) == Q
        for n in sorted({p["packets"] for p in choices("capacity_early").values()}):
            extra = int(r["entry_bits"]) * (n - Q)
            rows.append(
                {
                    "packing": r["packing"],
                    "packets": n,
                    "entry_bits": r["entry_bits"],
                    "extra_bits": extra,
                    "extra_bytes": ceil(extra / 8),
                }
            )
    assert len({(r["packing"], r["packets"]) for r in rows}) == len(rows) and rows
    write(OUT / "capacity_cost.csv", rows)


def results():
    runs, cov, old = capacity_check("capacity")
    full = {**runs, **old}
    for phase in ("control", "held"):
        ref, c = checked(phase)
        full.update({k: v for k, v in ref.items() if k[0] in REFERENCES})
        cov.update({k: v for k, v in c.items() if k[0] in REFERENCES})
    records = []
    for (arm, s), batch in group(runs.values(), "arm", "seed").items():
        for row in batch:
            for field in ("loads", "original_misses", "reference_residual", "reference_timely"):
                assert cov[key(row)][field] == cov["fast", "0", row["window"]][field]
        for scope, items in scopes(batch):
            row = {"arm": arm, "scope": scope, "seed": s}
            row.update(paired(items, full, cov))
            row.update(contrast(items, full, items[0]["parent"], "small_queue"))
            row.update(max_queue=max(int(r["max_queue"]) for r in items))
            records.append(row)
    write(OUT / "capacity_seeds.csv", records)
    keys = ["arm", "scope"]
    fields = [k for k in records[0] if k not in [*keys, "seed"]]
    groups = group(records, *keys)
    summary = []
    for r in means(records, keys, fields):
        batch = groups[r["arm"], r["scope"]]
        for b in ("fast", "conventional", "small_queue"):
            r["paired_wins_vs_" + b] = sum(x["wins_vs_" + b] for x in batch)
        summary.append(r)
    write(OUT / "capacity_summary.csv", summary)


if __name__ == "__main__":
    early_summary()
    storage()
    results()
