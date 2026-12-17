"""Closed-loop screen and held-window trials. See measurement/brain/protocol.md."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean, mean

from online_runs import CONTROLS, STUDY, request, run, windows, write

ROOT = STUDY / "measurement/brain"
SEEDS = (811, 1627, 3203, 6419, 12829)
GEOMETRIC = 1
COUNTS = (1 << 32) - 1


def grid():
    base = {
        "router": "neural",
        "ttl": "adaptive",
        "cycles": 256,
        "mode": 0,
        "depth": 2,
        "degree": 0,
        "distance": 0,
        "passive": 0,
        "spacing": 4,
    }
    trial = {
        f"d{depth}_{cycles}": dict(
            base, depth=depth, ttl="adaptive" if cycles else "off", cycles=cycles
        )
        for depth in [1, 2]
        for cycles in [0, 16, 64, 256, 1024]
    }
    trial.update(
        passive=dict(base, passive=1),
        fixed=dict(base, ttl="fixed"),
        fixed1024=dict(base, ttl="fixed", cycles=1024),
        single=dict(base, degree=1),
        spacing2=dict(base, spacing=2),
        spacing8=dict(base, spacing=8),
    )
    return trial


def finalists():
    with (ROOT / "candidates.csv").open() as data:
        names = [r["arm"] for r in csv.DictReader(data)]
    # Preserve distinct learning opportunities even when initialization has no B
    # edges. Compare fixed, fresh and adaptive settings and both traversal depths.
    pick = [names[0], "fixed1024", "d2_0"]
    for depth in (1, 2):
        pick.append(next(n for n in names if n.startswith(f"d{depth}_") and grid()[n]["cycles"]))
    for n in names:
        if len(set(pick)) >= 5:
            break
        pick.append(n)
    return {n: grid()[n] for n in dict.fromkeys(pick)}


def qualification():
    settings = finalists()
    settings["d2_1024"] = grid()["d2_1024"]
    return settings


def select(rows, settings):
    trials = []
    for arm, params in settings.items():
        group = [x for x in rows if x["arm"] == arm]
        assert len(group) == 8 and {x["window"] for x in group} == {
            w.split("__")[0] + "__o0" for w in windows()
        }
        trials.append(
            dict(
                arm=arm,
                **params,
                ipc=geometric_mean(x["ipc"] for x in group),
                bytes_ki=geometric_mean(x["dram_bytes_per_ki"] for x in group),
                macs=mean(x.get("learned_macs", 0) for x in group),
            )
        )
    return sorted(trials, key=lambda r: (-r["ipc"], r["bytes_ki"], r["macs"], r["arm"]))


def selection():
    """Read the winning machine and its measurement interval from the early sweep."""
    with (ROOT / "finalists.csv").open() as f:
        winner = next(csv.DictReader(f))
    arm = winner["arm"]
    settings = {k: type(v)(winner[k]) for k, v in grid()[arm].items()}
    with (ROOT / "tune.csv").open() as f:
        trials = [r for r in csv.DictReader(f) if r["arm"] == arm]
    ((seed, warmup, measure),) = {
        (int(r["seed"]), int(r["warmup"]), int(r["roi_insts"])) for r in trials
    }
    assert len(trials) == len(windows()) and {r["window"] for r in trials} == {
        w.split("__")[0] + "__o0" for w in windows()
    }
    return {
        "arm": arm,
        "settings": settings,
        "screen_seed": seed,
        "windows": len(trials),
        "warmup": warmup,
        "measure": measure,
    }


def variants():
    base = selection()["settings"]
    return {
        "joint": base,
        "transfer": dict(base, omit=True),
        "shared_leads": dict(base, omit=True, shared=True),
        "a_only": dict(base, b=False),
        "b_only": dict(base, a=False),
        "closest": dict(base, mode=GEOMETRIC),
        "matched": dict(base, mode=3),
        "pointers": dict(base, mode=2),
        "narrow": dict(base, narrow=True),
        "counts": dict(base, degree=COUNTS),
        "counts4": dict(base, rule=True),
        "gate_only": dict(base, rule=True, mode=GEOMETRIC),
        "degree": dict(base, degree=1 if base["degree"] != 1 else 0),
        "depth": dict(base, depth=3 - base["depth"]),
        "reuse": dict(
            base,
            ttl="off" if base["ttl"] != "off" else "adaptive",
            cycles=0 if base["ttl"] != "off" else 256,
        ),
        "open_b": dict(base, router="open_b"),
        "charged": dict(base, router="charged"),
        "open": dict(base, router="open"),
    }


def model(arm, seed, window, params, phase):
    program = window.split("_")[1] if params.get("omit") else "full"

    def path(part):
        if not params.get(part, True):
            return "off"
        stem = program if part == "b" or program == "full" else "omit_" + program
        if part == "b" and params.get("narrow"):
            stem = "narrow"
        file = ROOT / part / "models" / f"{stem}_{seed}.txt"
        if not file.is_file():
            raise FileNotFoundError(file)
        if part == "a" and params.get("rule"):
            # The top feasible net credit among the early count-only sweeps.
            with (ROOT / "a/rule_calibration.csv").open() as table:
                (best,) = [
                    r
                    for r in csv.DictReader(table)
                    if r["tag"].startswith("rule_") and r["best_net"] == "1"
                ]
            cut = best["tag"].rsplit("_", 1)[1]
            fields = file.read_text().splitlines()[0].split()
            assert fields[0] == "A1" and len(fields) == 14
            degree = int(fields[9])
            # An identity tap reads each already normalized bin. One extra
            # comparator round per additional line, no neural MACs.
            text = (
                " ".join(fields[:8] + ["1", str(degree), "0", "0", str(1 + degree), cut])
                + "\n1\n0 0 0\n"
            )
            file = ROOT / "configs" / "rule" / f"{stem}_{seed}.txt"
            file.parent.mkdir(exist_ok=True, parents=True)
            if not file.exists() or file.read_text() != text:
                file.write_text(text)
        if part == "b" and params.get("shared"):
            # Diagnostic only. Restore full-model lead distances without touching
            # fold-specific weights, rejection thresholds or support counts.
            shared = (
                (ROOT / part / "models" / f"full_{seed}.txt").read_text().splitlines()[0].split()
            )
            head, body = file.read_text().split("\n", 1)
            assert len(shared) == len(head.split()) == 8
            text = " ".join(head.split()[:5] + shared[5:]) + "\n" + body
            file = ROOT / "configs" / "leads" / f"{stem}_{seed}.txt"
            file.parent.mkdir(exist_ok=True, parents=True)
            if not file.exists() or file.read_text() != text:
                file.write_text(text)
        if part == "c":
            life = params["cycles"] if params["ttl"] != "off" else 0
            head, body = file.read_text().split("\n", 1)
            words = head.split()
            assert words[0] == "brain1"
            words[4] = str(life)
            text = " ".join(words) + "\n" + body
            file = ROOT / "configs" / "indicator" / f"{stem}_{seed}_{life}.txt"
            file.parent.mkdir(exist_ok=True, parents=True)
            if not file.exists() or file.read_text() != text:
                file.write_text(text)
        return str(file.relative_to(STUDY))

    values = [
        params[k]
        for k in ("router", "ttl", "mode", "depth", "degree", "distance", "passive", "spacing")
    ]
    text = " ".join(map(str, ["joint1", path("a"), path("b"), path("c"), *values])) + "\n"
    directory = (
        ROOT
        / "configs"
        / ("early" if phase in ("screen", "steady", "tune") else "test")
        / str(seed)
        / program
    )
    directory.mkdir(exist_ok=True, parents=True)
    out = directory / (arm + ".txt")
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return directory


def tasks(phase, which, seeds, subset):
    if phase in ("screen", "steady", "tune"):
        arms = grid() if phase == "screen" or which else finalists()
        default = ["fast", *arms]
        if phase == "tune":
            arms = qualification()
            default = list(arms)
    elif phase == "control" or which == "fast":
        arms = {}
        default = list(CONTROLS)
    else:
        arms = variants()
        default = ["joint"] if phase == "full" else [*CONTROLS, *arms]
    selected = which.split(",") if which else default
    warm, size = {
        "screen": (250000, 500000),
        "steady": (5000000, 5000000),
        "short": (250000, 1000000),
    }.get(phase, (5000000, 20000000))
    for seed in seeds:
        for w in windows(subset):
            if phase in ("screen", "steady", "tune"):
                w = w.split("__")[0] + "__o0"
            for arm in selected:
                control = arm in CONTROLS
                if control and seed != seeds[0]:
                    continue
                d = None if control else model(arm, seed, w, arms[arm], phase)
                job = request(w, arm, warm, size, d)
                if phase == "full":
                    job["outcomes"] = "inclusive_l1_l2"
                yield 0 if control else seed, job


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["screen", "steady", "tune", "full", "short", "control"])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--arms")
    p.add_argument("--windows")
    p.add_argument("--seeds")
    p.add_argument("--output")
    p.add_argument("--summary-only", action="store_true")
    o = p.parse_args()
    if o.phase == "full":
        os.environ["NP_LOG_OUTCOMES"] = "1"
    else:
        os.environ.pop("NP_LOG_OUTCOMES", None)
    seeds = (
        list(map(int, o.seeds.split(",")))
        if o.seeds
        else (SEEDS[:1] if o.phase in ("screen", "steady", "tune", "control") else SEEDS)
    )
    todo = list(tasks(o.phase, o.arms, seeds, o.windows))
    print(o.phase, len(todo), flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=o.jobs) as pool:
        pending = {
            pool.submit(run, job, "brain_" + o.phase, o.summary_only): seed for seed, job in todo
        }
        for future in as_completed(pending):
            row = future.result()
            row["seed"] = pending[future]
            rows.append(row)
            print(
                len(rows),
                len(todo),
                row["window"],
                row["arm"],
                row["seed"],
                round(row["ipc"], 5),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(ROOT / ((o.output or o.phase) + ".csv"), rows)
    if o.phase in ("screen", "steady", "tune") and not o.arms and not o.windows:
        if o.phase == "screen":
            write(ROOT / "candidates.csv", select(rows, grid()))
            return
        if o.phase == "steady":
            write(ROOT / "warm_rank.csv", select(rows, finalists()))
            return
        ranked = select(rows, qualification())
        if o.output and o.output != "tune":
            print(json.dumps(ranked[0], indent=2))
            return
        write(ROOT / "finalists.csv", ranked)
        print(json.dumps(selection(), indent=2))


if __name__ == "__main__":
    main()
