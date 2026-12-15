"""Report paired uncertainty, window shifts and an explicit storage allocation."""

from collections import defaultdict
from math import ceil
from statistics import mean, stdev

from plan_io import FROZEN, LATER, SEEDS, read, write


def group(rows, *names):
    parts = defaultdict(list)
    for r in rows:
        parts[tuple(r[n] for n in names)].append(r)
    return parts


def reports():
    main = read("later")
    variants = main + [r for r in read("paired") if r["variant"] == "minimum"] + read("stress")
    groups = group(variants, "variant", "seed")
    totals = {k: sum(int(x["net"]) for x in rows) for k, rows in groups.items()}
    diff = []
    for name in sorted({r["variant"] for r in variants}):
        for ref in (
            ["joint", "minimum"]
            if not name.startswith("joint_")
            else ["joint", "minimum_" + name.split("_")[1]]
        ):
            delta = [totals[name, str(s)] - totals[ref, str(s)] for s in SEEDS]
            diff.append(
                dict(
                    variant=name,
                    reference=ref,
                    mean=mean(delta),
                    sd=stdev(delta),
                    **{f"s{s}": n for s, n in zip(SEEDS, delta, strict=True)},
                )
            )
    write("differences", diff)
    per = group(variants, "window", "variant")
    windows = []
    for w in LATER:
        rr = per[w, "joint"]
        row = {"window": w, "gaps": rr[0]["gaps"], "baseline": rr[0]["baseline"]}
        for n in [
            "pf",
            "A_only",
            "B_only",
            "joint",
            "minimum",
            "B_query",
            "routed",
            "full",
            "omit",
            "A_scalar",
            "A_rule",
            "A_compact",
        ]:
            row[n] = mean(int(r["net"]) for r in per[w, n])
        row["sd"] = stdev(int(r["net"]) for r in rr)
        for k in [
            "gained",
            "lost",
            "a_lines",
            "roots",
            "children",
            "pf_lines",
            "from_a",
            "from_b",
            "both",
            "from_pf",
        ]:
            row[k] = mean(int(r[k]) for r in rr)
        windows.append(row)
    write("windows", windows)
    pairs = read("load_pairs")

    def aggregate(fields):
        for key, rows in group(pairs, *fields).items():
            d = dict(zip(fields, key, strict=True))
            for col in list(pairs[0])[3:]:
                d[col] = sum(int(r[col]) for r in rows) / len(SEEDS)
            d["net"] = d["joint"] - d["base"]
            yield d

    by_pc = sorted(aggregate(["window", "pc"]), key=lambda r: -r["net"])
    write("instructions", by_pc)
    write("attribution", aggregate([]))


def allocation():
    # The two hardware queues hold snapshots rather than pointers into the trace.
    occ = {
        key[0]: max(int(r["staged"]) for r in rows)
        for key, rows in group(read("occupancy"), "variant").items()
    }
    costs = []
    for name, afile, cfile, learned, delta in [
        ("joint", "selected", "", False, True),
        ("A_compact", "compact", "", False, True),
        ("B_query", "selected", "", False, False),
        ("routed", "scalar", "small", False, True),
        ("full", "selected", "selected", True, True),
    ]:
        a = read("a/" + afile)[0]
        abits = (
            sum(int(a[k]) for k in ("model_bytes", "state_bytes", "history_bytes", "queue_bytes"))
            * 8
        )
        entries = FROZEN["state"]["slots"]
        cap = FROZEN["gate"]["queue"]
        storage = {
            "indicator": 21570,
            "engine": 44021,
            "local": abits,
            "discovery": 14296 + cap * 192 * 8 - (0 if delta else 16 * 256),
            "context": entries * (2 * 47 + 2 * 32 + 2 * 12 + 5 + 64 + 1),
            "buffer": 4 * (41 + 2 * 32 + 1 + 512),
            "returns": cap * (47 * 2 + 24 * 8 + 16 * 2 + 4 + 32 * 2 + 2 + 1 + 12),
            "staged": occ[name] * 512,
            "completions": 32 * cap,
            "pressure": cap * (47 + 41 + 32 + 1) if cfile else 0,
            "gate": int(read("c/" + cfile)[0]["model_bits"]) if cfile else 0,
            "advance": int(read("advance/selected")[0]["bits"]) if learned else 0,
            "scratch": 8 * (24 + 16 + 4 * 4 + 10 * 4),
        }
        costs.append(
            dict(
                variant=name,
                staging_slots=occ[name],
                **storage,
                bits=sum(storage.values()),
                bytes=ceil(sum(storage.values()) / 8),
            )
        )
    write("storage_bits", costs)


if __name__ == "__main__":
    reports()
    allocation()
