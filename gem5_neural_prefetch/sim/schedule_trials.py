"""Change launch timing after root scoring. Use one schedule for every program."""

import argparse
import hashlib
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import geometric_mean

from batch_slots import paced
from dual_data import EARLY, LATER, SEEDS
from group_trials import (
    BASE,
    STUDY,
    WORK,
    original,
    policy,
    publish,
    read,
    request,
    run,
    write,
)
from group_trials import OUT as GROUPS
from list_trials import freeze

OUT = GROUPS.parent / "schedule"
RAW = WORK.parent / "schedule"
PHASES = ("pairs", "timing", "context", "screen", "refine", "later")
LEADS = (16, 32, 48, 64, 96, 128)
SPACING = (0, 1, 2, 4)
PARENT = {"steps": 32, "spacing": 4, "order": 0, "parallel": 0, "pre": 0, "gate": "fixed"}
ORDERS = ("unchanged", "charge", "reverse", "urgency", "exposure")
GATES = ("slack1", "slack2", "slack3", "slack4", "grant", "full", "blind")


def after(phase):
    return json.loads((OUT / (phase + ".json")).read_text())


def arms(phase):
    if phase == "pairs":
        return {"parent": PARENT, "grant": dict(PARENT, gate="grant")}
    if phase == "context":
        return {mask: dict(PARENT, gate=mask) for mask in ("full", "blind")}
    if phase == "timing":
        # Single interventions. Reuse the measured parent from pairs.
        return {
            "earlier": dict(PARENT, steps=2 * PARENT["steps"]),
            "spacing": dict(PARENT, spacing=min(s for s in SPACING if s)),
            "urgency": dict(PARENT, order=ORDERS.index("urgency"), parallel=1),
            "exposure": dict(PARENT, order=ORDERS.index("exposure"), parallel=1),
        }
    if phase == "screen":
        return {
            f"d{d}_s{s}": dict(PARENT, steps=d, spacing=s)
            for d, s in itertools.product(LEADS, SPACING)
        }
    anchor = after("screen")["policy"]
    if phase == "refine":
        options = {"launch": anchor}
        options.update({name: dict(anchor, order=i) for i, name in enumerate(ORDERS) if i})
        options.update(
            {
                name + "_overlap": dict(anchor, order=i, parallel=1)
                for i, name in enumerate(ORDERS)
                if i >= 2
            }
        )
        options.update({name: dict(anchor, gate=name) for name in GATES})
        for i, name in enumerate(["pre_cost", "filter"], 1):
            options[name] = dict(anchor, pre=i)
        return options
    assert phase == "later"
    return after("refine")["test"]


def keys(phase):
    options = arms(phase)
    for s in SEEDS if phase == "later" else SEEDS[:1]:
        for w in LATER if phase == "later" else EARLY:
            for arm in options:
                if arm != "parent" or s == SEEDS[0]:
                    yield arm, s, w


def config(arm, phase, s, w, spec):
    base = "open_root" if spec["gate"] == "grant" else "fixed"
    parent = policy("head" if phase == "later" else "profile", base, s, w)
    fields = (parent / (base + ".txt")).read_text().split()
    assert fields[11] == "4" and fields[-1] == "return1"
    assert (STUDY / fields[2]).read_text().split()[6] == "32"
    # Change the actual scaled-index lead after scoring, never the feature
    # used by the frozen gate, stream learning or the reuse key.
    fields[11] = str(max(1, spec["spacing"]))
    gate = spec["gate"]
    slack = int(gate[-1]) if gate.startswith("slack") else 0
    fields += ["schedule1", str(spec["steps"]), str(spec["order"]), str(slack)]
    if spec["pre"] or not spec["spacing"] or spec["parallel"]:
        fields += [
            "stream1",
            str(spec["pre"]),
            str(int(not spec["spacing"])),
            str(spec["parallel"]),
        ]
    if gate in ("full", "blind"):
        image = OUT / "models" / f"{gate}_{s}.txt"
        (stamp,) = [
            r
            for r in read(OUT / "pressure_selected.csv")
            if r["mask"] == gate and int(r["seed"]) == s
        ]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == stamp["sha256"]
        fields += ["pressure1", str(after("pressure")["period"]), str(image.relative_to(STUDY))]
    folder = RAW / "configs" / phase / str(s) / w
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder / (arm + ".txt"), " ".join(fields) + "\n")
    return folder


def build(phase, arm, s, w, spec):
    folder = config(arm, phase, s, w, spec)
    job = request(w, arm, BASE["warmup"], BASE["measure"], folder)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    if phase == "pairs":
        job["pressure_samples"] = 256
    return job


def neural_choice(rank, options):
    # Keep the two neural permissions active. A forced cutoff, a masked
    # input, a queue rule and a delay with no logic are controls.
    for row in rank:
        arm = row["arm"]
        spec = options[arm]
        if spec["gate"] in ("fixed", "full") and spec["order"] != 1 and spec["pre"] != 1:
            return arm
    raise ValueError("The timing-only neural control is missing")


def shortlist(rank, options):
    # Test the winner, the timing change alone, a matched priority/charge
    # comparison, both neural contexts, a queue rule and an open-root control.
    def first(names):
        return next(r["arm"] for r in rank if r["arm"] in names)

    priority = first(["exposure_overlap", "urgency_overlap", "reverse_overlap"])
    slack = first([g for g in GATES if g.startswith("slack")])
    selected = [
        "launch",
        "charge",
        "exposure",
        "exposure_overlap",
        priority,
        "filter",
        "pre_cost",
        slack,
        "grant",
        "full",
        "blind",
        rank[0]["arm"],
        neural_choice(rank, options),
    ]
    return {"parent": PARENT, **{a: options[a] for a in selected}}


def calibrate(phase, rows, options):
    base = {(s, w): r for (s, w), r in original("advance_early").items() if s == SEEDS[0]}
    ranking = []
    for arm, spec in options.items():
        pairs = [(r, base[r["seed"], r["window"]]) for r in rows if r["arm"] == arm]
        assert len(pairs) == len(EARLY)
        if spec == PARENT:
            for x, p in pairs:
                for k in (
                    "online_ticks",
                    "load_wait_ticks",
                    "dram_bytes",
                    "issued_btu",
                    "used_btu",
                ):
                    assert int(x[k]) == int(p[k]), (x["window"], k, x[k], p[k])
        ratios = [x["ipc"] / float(p["ipc"]) for x, p in pairs]
        traffic = [x["dram_bytes_per_ki"] / float(p["dram_bytes_per_ki"]) for x, p in pairs]
        ranking.append(
            dict(
                arm=arm,
                **spec,
                windows=len(pairs),
                wins=sum(u > 1 for u in ratios),
                ipc=100 * (geometric_mean(ratios) - 1),
                worst=100 * (min(ratios) - 1),
                dram=100 * (geometric_mean(traffic) - 1),
            )
        )
    ranking.sort(key=lambda r: (-r["ipc"], -r["worst"], r["dram"]))
    write(OUT / (phase + "_rank.csv"), ranking)
    if phase in ("pairs", "timing", "context"):
        return
    best = ranking[0]["arm"]
    decision = {"winner": best, "policy": options[best], "options": options}
    if phase == "refine":
        decision["neural"] = neural_choice(ranking, options)
        decision["test"] = shortlist(ranking, options)
    freeze(OUT / (phase + ".json"), decision)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--expand", nargs=2, metavar=("DONE_LOG", "WORKERS"))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    o = p.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    options = arms(o.phase)
    todo = [(s, build(o.phase, a, s, w, options[a])) for a, s, w in keys(o.phase)]
    print(o.phase, len(todo), flush=True)
    if o.prepare_only:
        return
    rows = []
    expand = (Path(o.expand[0]), int(o.expand[1])) if o.expand else None
    with ThreadPoolExecutor(max(o.jobs, expand[1] if expand else 0)) as pool:

        def simulate(seed, job):
            return run(job, "schedule_" + o.phase, o.summary_only)

        for (seed, _), row in paced(
            pool, simulate, todo, o.jobs, priority=o.phase == "pairs", expand=expand
        ):
            row.update(seed=seed, placement="L2")
            rows.append(row)
            print(
                len(rows),
                len(todo),
                row["window"],
                row["seed"],
                row["arm"],
                round(row["ipc"], 7),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / (o.phase + "_runs.csv"), rows)
    if o.phase != "later":
        calibrate(o.phase, rows, options)


if __name__ == "__main__":
    main()
