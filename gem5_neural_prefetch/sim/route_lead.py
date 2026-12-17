"""Sweep the projected lead for scaled B edges under the frozen routing policy."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean

from route_trials import (
    BASE,
    CONFIG,
    OUT,
    ROOT,
    SEEDS,
    STUDY,
    WORK,
    freeze,
    load,
    model,
    rank,
    read,
    request,
    run,
    windows,
    write,
)


def baseline():
    # typed1 stores three leads in order: direct, scaled and bitmap.
    values = set()
    for seed in SEEDS:
        header = (ROOT / "b/models" / f"full_{seed}.txt").read_text().splitlines()[0].split()
        assert header[0] == "typed1" and len(header) == 8
        values.add(int(header[6]))
    (scaled,) = values
    assert CONFIG["distance"] == 0  # A global override would hide per-form leads.
    return scaled, CONFIG["spacing"]


def name(scaled, spacing):
    return f"lead{scaled}_s{spacing}"


def grid():
    scaled, spacing = baseline()
    # Producer occurrences, not cache lines. Spacing applies to all ML packets.
    leads = (scaled // 2, scaled, 3 * scaled // 2, 2 * scaled, 3 * scaled, 4 * scaled)
    return {name(d, s): {"scaled": d, "spacing": s} for d in leads for s in (spacing, 1)}


def choices(phase):
    if phase == "lead_early":
        return grid()
    if phase == "advance_early":
        selected = load("lead.json")
        ref = grid()[selected["reference"]]
        settings = {selected["reference"]: ref, **selected["arms"]}
        return {
            "repeat_root": dict(ref, advance=0),
            **{"return_" + tag: dict(p, advance=1) for tag, p in settings.items()},
        }
    if phase in ("lead", "advance"):
        return load(phase + ".json")["arms"]
    raise ValueError(phase)


def early_reference():
    # Match the budgeted Stride + SPP reference used for the live coverage cohort.
    from brain_coverage import references

    wanted = {w.split("__")[0] + "__o0" for w in windows()}
    refs = references()
    assert all(int(refs[w]["instructions"]) == BASE["measure"] for w in wanted)
    return {w: float(refs[w]["ipc"]) for w in wanted}


def configure(seed, w, arm, p, template):
    # Keep the original model images and the held pooled_root descriptor intact.
    folder = WORK / "lead" / str(seed) / w / arm
    folder.mkdir(parents=True, exist_ok=True)
    tokens = template.split()
    spacing = tokens.index("list1") - 1
    assert tokens[0] == "joint1" and int(tokens[spacing]) == CONFIG["spacing"]
    header, body = (STUDY / tokens[2]).read_text().split("\n", 1)
    b = header.split()
    b[6] = str(p["scaled"])
    image = folder / "b.txt"
    image.write_text(" ".join(b) + "\n" + body)
    tokens[2] = str(image.relative_to(STUDY))
    tokens[spacing] = str(p["spacing"])
    if p.get("advance"):
        tokens.append("return1")
    (folder / (arm + ".txt")).write_text(" ".join(tokens) + "\n")
    return folder


def jobs(phase):
    policy = load("policy.json")
    assert policy["selected"] == "pooled_root"
    rule = policy["arms"]["pooled_root"]
    arms = choices(phase)
    early = phase.endswith("_early")
    for seed in SEEDS[:1] if early else SEEDS:
        for w in windows():
            if early:
                w = w.split("__")[0] + "__o0"
            root = model(seed, w, "pooled_root", rule)
            template = (root / "pooled_root.txt").read_text()
            for arm, p in arms.items():
                path = configure(seed, w, arm, p, template)
                job = request(w, arm, BASE["warmup"], BASE["measure"], path)
                job["args"] += ["--ml-dest", "L2"]
                job["outcomes"] = "head_wait_and_private"
                yield seed, job


def ordered(rows, refs, phase, arms):
    ranking = []
    for item in rank(arms, rows):
        arm = item["arm"]
        ratios = {r["window"]: float(r["ipc"]) / refs[r["window"]] for r in rows if r["arm"] == arm}
        assert set(ratios) == set(refs)
        worst = min(ratios, key=ratios.get)
        ranking.append(
            {
                **item,
                **arms[arm],
                "wins": sum(v > 1 for v in ratios.values()),
                "worst_ratio": ratios[worst],
                "worst_window": worst,
                "ipc_ratio": geometric_mean(ratios.values()),
            }
        )
    ranking.sort(key=lambda r: (-r["wins"], -r["worst_ratio"], -r["ipc"], r["dram"], r["arm"]))
    write(OUT / (phase + "_ranking.csv"), ranking)
    geometric = sorted(ranking, key=lambda r: (-r["ipc"], r["dram"], r["arm"]))
    return ranking, geometric


def choose(rows, refs, phase):
    arms = choices(phase)
    ranking, geometric = ordered(rows, refs, phase, arms)
    # Recomputing comparisons must leave the actual later runs reproducible.
    manifest = phase.removesuffix("_early") + ".json"
    if (OUT / manifest).exists():
        assert all(arms[k] == v for k, v in load(manifest)["arms"].items())
        return
    scaled, spacing = baseline()
    if phase == "advance_early":
        # Always pair the original distance with and without the new timing.
        diagnostic = "return_" + name(scaled, spacing)
        selected = next(r["arm"] for r in ranking if r["arm"] != "repeat_root")
        by_ipc = next(r["arm"] for r in geometric if r["arm"] != "repeat_root")
        # Choose a single deployment across both early comparisons.
        base = load("lead.json")["early"]
        winner = next(r for r in read(OUT / "lead_early_ranking.csv") if r["arm"] == base)

        def order(r):
            return (-int(r["wins"]), -float(r["worst_ratio"]), -float(r["ipc"]), float(r["dram"]))

        early = next(r for r in ranking if r["arm"] == selected)
        overall = selected if order(early) < order(winner) else base
        final = {a: arms[a] for a in (selected, by_ipc, diagnostic)}
        freeze(
            OUT / "advance.json",
            {
                "reference": "repeat_root",
                "overall": "pooled_root" if overall == name(scaled, spacing) else overall,
                "early": ranking[0]["arm"],
                "geometric": geometric[0]["arm"],
                "selected": selected,
                "geometric_followup": by_ipc,
                "diagnostic": diagnostic,
                "arms": final,
            },
        )
        return
    reference = name(scaled, spacing)
    diagnostic = name(2 * scaled, spacing)

    def followup(order):
        return next(r["arm"] for r in order if r["arm"] != reference)

    selected = followup(ranking)
    by_ipc = followup(geometric)
    # The held pooled_root results already supply the reference. Preserve the
    # unrestricted winners so a runner-up cannot be mistaken for an improvement.
    lock = {
        "reference": reference,
        "early": ranking[0]["arm"],
        "geometric": geometric[0]["arm"],
        "selected": selected,
        "geometric_followup": by_ipc,
        "diagnostic": diagnostic,
        "arms": {a: arms[a] for a in (selected, by_ipc, diagnostic)},
    }
    if reference in (lock["early"], lock["geometric"]):
        lock["note"] = (
            "The unchanged reference won at least one ranking. Use the held pooled_root "
            "runs for that winner. Its follow-up is the highest-ranked alternative."
        )
    freeze(OUT / "lead.json", lock)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["lead_early", "lead", "advance_early", "advance"])
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    cli.add_argument("--share-until", help="use --shared-jobs until this phase has finished")
    cli.add_argument("--shared-jobs", type=int, default=3)
    args = cli.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    phase = args.phase
    refs = early_reference() if phase.endswith("_early") else None
    arms = choices(phase)
    todo = list(jobs(phase))
    rows = run_matrix(args, phase, arms, todo, refs)
    if refs is not None:
        choose(rows, refs, phase)


def run_matrix(args, phase, arms, todo, refs):
    print(phase, len(todo), flush=True)
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {}
        while len(rows) < len(todo):
            shared = args.share_until and not (OUT / (args.share_until + ".csv")).exists()
            limit = min(args.shared_jobs, args.jobs) if shared else args.jobs
            while len(futures) < limit and len(rows) + len(futures) < len(todo):
                s, job = todo[len(rows) + len(futures)]
                futures[pool.submit(run, job, "routing_" + phase, args.summary_only)] = s
            ready = [f for f in futures if f.done()]
            if not ready:
                time.sleep(2)
                continue
            f = ready[0]
            row = f.result()
            row.update(seed=futures.pop(f), placement="L2", **arms[row["arm"]])
            if refs is not None:
                row["fast_ipc"] = refs[row["window"]]
                row["ipc_ratio"] = row["ipc"] / row["fast_ipc"]
            rows.append(row)
            print(
                len(rows),
                len(todo),
                row["arm"],
                row["seed"],
                row["window"],
                round(row["ipc"], 5),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / (phase + ".csv"), rows)
    return rows


if __name__ == "__main__":
    main()
