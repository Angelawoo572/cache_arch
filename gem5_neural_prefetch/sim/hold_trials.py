"""Observe or perturb readiness of predefined dynamic loads in full gem5 runs."""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

from batch_slots import capacity
from group_trials import (
    BASE,
    SEEDS,
    STUDY,
    WORK,
    prepare,
    read,
    request,
    run,
    windows,
    write,
)
from group_trials import OUT as GROUPS
from online_runs import digest

RAW = WORK.parent / "critical"
OUT = GROUPS.parent / "critical"
REPLICA = os.environ.get("NP_HOLD_REPLICA") == "1"
if REPLICA:
    # A different simulator build can change timing even with the same
    # instruction stream. Give each host its own baselines and delay plans.
    RAW, OUT = RAW / "replica", OUT / "replica"
LEARNED = ("root_broad",)
CONTROL = "fast"
PRIMARY = ("restore", "reverse")
PAIRED = ("exposed", "hidden", "exposed_one", "hidden_one")
PHASES = ("observe", "pair", "repeat", "confirm")


def plan(model, seed, w, kind):
    return RAW / str(seed) / w / (model + "_" + kind + ".bin")


def keys(phase):
    extra = phase in ("repeat", "confirm")
    for seed in SEEDS[1:] if extra else SEEDS[:1]:
        for w in windows():
            if phase == "observe":
                yield CONTROL, 0, w, "observe"
            for model in LEARNED:
                if phase in ("observe", "repeat"):
                    yield model, seed, w, "observe"
                else:
                    for k in PRIMARY if extra else PRIMARY + PAIRED:
                        yield model, seed, w, k


@lru_cache(None)
def records(arm):
    """Pair each original measurement with the audit of that exact run."""
    if arm == CONTROL:
        folder, stage = GROUPS, "head"
    else:
        assert arm in LEARNED
        folder, stage = GROUPS.parent / "dual", "later"

    def index(stem):
        rows = [r for r in read(folder / (stem + ".csv")) if r["arm"] == arm]
        table = {(r["seed"], r["window"]): r for r in rows}
        assert len(table) == len(rows)
        return table

    originals = index(stage)
    audits = index(stage + "_audit")
    assert originals.keys() == audits.keys()
    return {k: (row, audits[k]) for k, row in originals.items()}


def archive(arm, seed, w):
    row, audit = records(arm)[str(seed), w]
    path = STUDY / row["run"]
    manifest = path / "complete.json"
    assert path.name == audit["manifest"][:16] and digest(manifest) == audit["manifest"]
    original = json.loads(manifest.read_text())
    assert (original["window"], original["arm"]) == (w, arm)
    return row, audit, original


def observed_job(arm, seed, w):
    if REPLICA:
        from transfer_trials import build

        return build(w, arm, int(seed))
    if arm == CONTROL:
        # Use the same Fast configuration as the original observer.
        return prepare("head", arm, 0, w)
    _, _, original = archive(arm, seed, w)
    args = original["args"]
    cfg = Path(args[args.index("--neural-config") + 1])
    j = request(w, arm, BASE["warmup"], BASE["measure"], cfg.parent)
    j["args"] += ["--ml-dest", "L2"]
    j.update(outcomes="head_wait_and_private", rob_and_fills=True)
    # Only substitute the simulator with the backend delay hook enabled.
    for k in ("args", "mode", "warmup", "measure", "sha256", "outcomes", "rob_and_fills"):
        assert j[k] == original[k], (w, seed, k)
    for name, stamp in original["inputs"].items():
        if name != original["gem5"]:
            assert j["inputs"][name] == stamp, name
    return j


def job(model, s, w, kind):
    arm = CONTROL if kind == "reverse" else model
    j = observed_job(arm, s, w)
    j["log_codec"] = "zstd"
    if kind == "observe":
        j["hold"] = "observe"
    else:
        path = plan(model, s, w, kind)
        j["hold"] = str(path)
        j["sha256"][str(path)] = digest(path)
    return j


def one(key, summary):
    model, s, w, kind = key
    j = job(*key)
    r = run(j, "hold_" + kind, summary)
    r.update(model=model, seed=s, case=kind, placement="L2")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--expand",
        type=str,
        nargs=2,
        action="append",
        default=[],
        metavar=("DONE_FILE", "JOBS"),
        help="Allow extra workers after a neighboring batch reports PASS",
    )
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--pilot", action="store_true", help="Run one window with identical manifest")
    args = p.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    if REPLICA:
        from transfer_trials import verify_design

        verify_design()
    todo = list(keys(args.phase))
    if args.pilot:
        todo = [k for k in todo if k[2] == windows()[0]]
    rows = []
    print(args.phase, len(todo), flush=True)
    # Only grow at a completed simulation boundary. Changing parallelism
    # never changes a job, its arguments, or its result key.
    limits = [(Path(f), int(n)) for f, n in args.expand]
    pending = iter(todo)
    running = set()
    with ThreadPoolExecutor(max([args.jobs] + [n for _, n in limits])) as pool:
        while len(rows) < len(todo):
            limit = max(
                [args.jobs]
                + [n for f, n in limits if f.exists() and "PASS" in f.read_text().splitlines()]
            )
            if not args.summary_only:
                limit = capacity(len(running), limit)
            while len(running) < limit:
                k = next(pending, None)
                if k is None:
                    break
                running.add(pool.submit(one, k, args.summary_only))
            if not running:
                time.sleep(10)
                continue
            done = wait(running, timeout=30, return_when=FIRST_COMPLETED).done
            if not done:
                continue
            f = next(iter(done))
            running.remove(f)
            r = f.result()
            assert int(r["hold_loads"]) == int(r["load_commits"])
            rows.append(r)
            print(
                len(rows),
                len(todo),
                r["model"],
                r["seed"],
                r["window"],
                r["case"],
                r["hold_applied"],
                r["hold_missed"],
                r["cycles"],
                flush=True,
            )
    rows.sort(key=lambda r: (r["model"], r["seed"], r["window"], r["case"]))
    write(OUT / (args.phase + ("_pilot" if args.pilot else "") + ".csv"), rows)


if __name__ == "__main__":
    main()
