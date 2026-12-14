"""Count a dynamic demand once, requiring all its missing lines."""

import csv
from collections import Counter, defaultdict

from warning_extract import write_rows
from trigger_replay import RAW, REPORT, read

TAPS = {"C": 3, "P": 12, "F": 48, "CP": 15, "CF": 51, "PF": 60, "all": 63}
A, B = 21, 42
METRICS = ("count", "stall_ticks", "d32", "d32_ticks", "late", "onset", "onset_ticks", "original")


def covers(row, mask):
    return bool(row["mask"] & mask and row["other_mask"] & mask)


def split(row, scope):
    a, b = covers(row, scope & A), covers(row, scope & B)
    if a or b:
        return "both" if a and b else ("a_only" if a else "b_only")
    return "mixed" if covers(row, scope) else "neither"


def summarize(rows, scope):
    totals = Counter()
    for r in rows:
        n = r["count"]
        a, b = covers(r, scope & A), covers(r, scope & B)
        totals["gaps"] += n
        totals["stall_ticks"] += r["stall_ticks"]
        totals["a"] += a * n
        totals["b"] += b * n
        totals[split(r, scope)] += n
        if covers(r, scope):
            for m in METRICS:
                totals["hit_" + m] += r[m]
            totals["hit_split"] += r["split"] * n
            totals["a_ticks"] += a * r["stall_ticks"]
            totals["b_ticks"] += b * r["stall_ticks"]
            totals["exclusive"] += (not covers(r, 63 ^ scope)) * n
        for m in METRICS[2:]:
            totals["total_" + m] += r[m]
    assert totals["hit_count"] + totals["neither"] == totals["gaps"]
    assert totals["a"] + totals["b"] - totals["both"] + totals["mixed"] == totals["hit_count"]
    keys = [
        "gaps",
        "a",
        "b",
        "a_only",
        "both",
        "b_only",
        "mixed",
        "neither",
        "hit_count",
        "exclusive",
        "stall_ticks",
        "hit_stall_ticks",
        "a_ticks",
        "b_ticks",
        "hit_split",
    ]
    keys += [s + m for m in METRICS[2:] for s in ("total_", "hit_")]
    result = {k: totals[k] for k in keys}
    result["reach"] = totals["hit_count"] / totals["gaps"]
    result["weight"] = totals["hit_stall_ticks"] / totals["stall_ticks"]
    return result


def load_rows(folder, stem):
    with (folder / (stem + ".csv")).open() as f:
        return [
            {k: (v if k == "profile" else int(v)) for k, v in r.items()} for r in csv.DictReader(f)
        ]


def main():
    all_rows = defaultdict(list)
    perwin, launches, taps, masks, choices = [], [], [], [], []
    ledgers = read("extraction")
    options = {r["name"]: r for r in read("options")}
    assert len({r["period"] for r in ledgers}) == 1
    for r in ledgers:
        w = r["window"]
        d = RAW / w
        subset = "early" if w.endswith("__o0") else "later"
        groups = defaultdict(list)
        for entry in load_rows(d, "masks"):
            groups[entry["profile"]].append(entry)
            if entry["profile"] == "reference":
                masks.append(dict(window=w, **entry))
        assert set(options) == set(groups)
        for e in load_rows(d, "taps"):
            taps.append(dict(window=w, **e))
        fixed = load_rows(d, "choices")
        for tap, tag in enumerate("CPF"):
            subset_fixed = [e for e in fixed if e["tap"] == tap]
            for name in groups:
                if not name.startswith("fixed_"):
                    continue
                limit = int(name.split("_")[1])
                choices.append(
                    {
                        "window": w,
                        "tap": tag,
                        "outputs": limit,
                        "events": sum(e["triggers"] for e in subset_fixed),
                        "direct": sum(e["a_proposals"] for e in subset_fixed),
                        "projected": sum(
                            e["triggers"] * min(limit, e["b_candidates"]) for e in subset_fixed
                        ),
                    }
                )
        ops = {z["profile"]: z for z in load_rows(d, "budgets")}
        counts = {}
        for name, data in groups.items():
            for part in ("all", subset):
                all_rows[part, name].extend(data)
            for scope in (
                TAPS if name in ("reference", "any_preissue", "observed_service") else ("all",)
            ):
                item = summarize(data, TAPS[scope])
                perwin.append(dict(window=w, profile=name, tap=scope, **item))
            assert item["gaps"] == int(r["gaps"]) and item["stall_ticks"] == int(r["stall_ticks"])
            assert item["total_d32"] == int(r["joint_gap"])
            counts[name] = item["hit_count"]
            if int(options[name]["schedule"]):
                e = ops[name]
                assert e["deliveries"] >= item["hit_count"]
                assert e["launches"] <= int(r["loads"]) // int(options[name]["activation"])
                assert e["peak_pending"] <= int(options[name]["queue"])
                assert e["deliveries"] <= e["launches"] * int(options[name]["outputs"])
                launches.append(dict(window=w, **e))
        for axis in ("pages", "decision", "service", "translation", "fields", "span", "relative"):
            nums = sorted(
                (int(k.split("_")[1]), v) for k, v in counts.items() if k.startswith(axis + "_")
            )
            y = [v for _, v in nums]
            assert y == sorted(y, reverse=axis in ("decision", "service", "translation")), (
                w,
                axis,
                y,
            )
        for k in ("no_armed_plan", "only_pages", "cap_all_A", "cap_all_B", "cap_all_AB"):
            assert counts[k] <= counts["reference"] <= counts["any_preissue"]
    rows = []
    for (subset, name), group in all_rows.items():
        scheduled = int(options[name]["schedule"]) != 0
        for tag in ("all",) if scheduled else TAPS:
            meta = {"subset": subset, "profile": name, "tap": tag}
            rows.append(dict(**meta, **summarize(group, TAPS[tag])))
    write_rows(REPORT / "summary.csv", rows)
    write_rows(REPORT / "windows.csv", perwin)
    write_rows(REPORT / "patterns.csv", masks)
    write_rows(REPORT / "fixed_actions.csv", choices)
    write_rows(REPORT / "taps.csv", taps)
    write_rows(REPORT / "resources.csv", launches)
    for s in rows:
        if s["subset"] == "all" and (s["profile"] == "reference" or s["tap"] == "all"):
            print(
                s["profile"],
                s["tap"],
                s["hit_count"],
                s["a"],
                s["b"],
                s["both"],
                s["mixed"],
                s["hit_d32"],
                f"{s['reach']:.2%}",
                f"{s['weight']:.2%}",
            )


if __name__ == "__main__":
    main()
