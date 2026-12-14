"""Matched single-port controls. Change one tap's output count at a time."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from indicator_data import OUT, RAW, STUDY, read, save, windows
from indicator_sweep import CFG, kernel, later

GATES = ("all", "react", "credit", "lean_credit", "gap")


def run(row, matched=False):
    w = row["window"]
    d = RAW / w
    thresholds = {
        r["gate"]: r["cutoff"] for r in read(OUT / "compact_cutoffs.csv") if r["width"] == "1"
    }
    if matched:
        # Select by earlier out-of-fold stall share, once for all later phases.
        objective = {}
        for r in read(OUT / "early_paired.csv"):
            if r["choice"] == "packed":
                key = (r["lanes"], r["gate"])
                objective[key] = objective.get(key, 0) + (
                    int(r["gained_ticks"]) + int(r["common_ticks"])
                ) / int(r["stall_ticks"])
        common = set.intersection(*[{k for k, g in objective if g == gate} for gate in GATES])
        policy = max(sorted((k, g) for k, g in objective if k in common), key=objective.get)[0]
    lines = []
    for delay in [16, 8] if later(w) else [16]:
        for service in [128, -1]:
            for gate in GATES:
                widths = [("-", 1)]
                if gate in ("credit", "all"):
                    widths += [
                        (t + str(k) + ".u8", k) for t in "CPF" for k in CFG["issue_width"] if k > 1
                    ]
                elif gate in ("lean_credit", "gap", "react"):
                    widths += [("F" + str(k) + ".u8", k) for k in CFG["issue_width"] if k > 1]
                for lanes, k in widths:
                    if matched and lanes.removesuffix(".u8") != policy:
                        continue
                    name = f"{gate}_{delay}_{service}_{lanes}"
                    lines.append(
                        f"{name} {gate}_one.u8 {thresholds[gate]} {delay} {service} {k} 4 8 {lanes}"
                    )
    (d / "pairs.txt").write_text("\n".join(lines) + "\n")
    suffix = "" if later(w) else "_out_" + kernel(w)
    subprocess.run(
        [
            str(RAW / "infer"),
            str(d),
            str(RAW / "trees"),
            row["period"],
            str(STUDY / "raw/m11" / w),
            row["enable_tick"],
            "--same" if matched else "--paired",
            *[k + "=" + k + suffix for k in GATES[2:]],
        ],
        check=True,
    )
    controls = read(d / "pairs.csv")
    assert len(controls) == len(lines)
    data = {r["name"]: r for r in controls}
    output = []
    saved = [r for r in read(OUT / "compact_windows.csv") if r["window"] == w and r["width"] == "1"]
    for change in read(d / "changes.csv"):
        choice = change["choice"]
        r = data[change["name"]]
        gate = r["scorefile"].removesuffix("_one.u8")
        ref = r["lane_file"] if matched else "-"
        base = data[f"all_{r['decision']}_{r['service']}_{ref}"]
        record = {
            "window": w,
            "gate": gate,
            "decision": r["decision"],
            "service": r["service"],
            "lanes": r["lane_file"].removesuffix(".u8"),
            "choice": choice,
            "cutoff": r["cutoff"],
        }
        for key in (
            "gaps",
            "stall_ticks",
            "selected",
            "accepted",
            "reserved",
            "onset",
            "d32",
            "blocked_interval",
            "blocked_queue",
            "selected_positive",
            "accepted_positive",
        ):
            record[key] = int(r[key])
        for key, val in change.items():
            if key not in ("name", "choice"):
                record[key] = int(val)
        for suffix in ("", "_ticks"):
            assert record["gained" + suffix] + record["common" + suffix] == int(r[choice + suffix])
            assert record["lost" + suffix] + record["common" + suffix] == int(base[choice + suffix])
        for key in ("onset", "d32"):
            record["hit_" + key] = int(r[choice + "_" + key])
        if later(w) and gate in GATES[2:] and r["lane_file"] == "-":
            control = next(
                x
                for x in saved
                if x["gate"] == gate + "_one"
                and x["decision"] == r["decision"]
                and x["service"] == r["service"]
            )
            assert all(
                control[k] == r[k]
                for k in (choice, choice + "_ticks", "selected", "accepted", "reserved")
            )
        if matched:
            for tap in "CPF":
                record["accepted_" + tap] = int(r["accepted_" + tap])
                record["fragments_" + tap] = int(
                    r[("useful" if choice == "packed" else "preset") + "_" + tap]
                )
        output.append(record)
    assert len(output) == 2 * len(lines)
    print("paired", w, flush=True)
    return output


def evaluate(held, matched=False):
    prefix = "" if held else "early_"
    if matched:
        prefix = "same_"
    with ThreadPoolExecutor(8) as pool:
        rows = [
            r
            for block in pool.map(
                partial(run, matched=matched), [w for w in windows() if later(w["window"]) == held]
            )
            for r in block
        ]
    save(prefix + "paired_windows.csv", rows)
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("gate", "decision", "service", "lanes", "choice", "cutoff"))
        group = groups.setdefault(
            key, {k: v for k, v in r.items() if isinstance(v, str) and k != "window"}
        )
        for k, v in r.items():
            if isinstance(v, int):
                group[k] = group.get(k, 0) + v
    assert len(groups) * 8 == len(rows)
    save(prefix + "paired.csv", list(groups.values()))


if __name__ == "__main__":
    evaluate(False)
    evaluate(True)
    evaluate(True, matched=True)
