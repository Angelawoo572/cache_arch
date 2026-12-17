"""Measure complementary paths on the unmodified program, never on shuffled instructions."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from route_trials import (
    BASE,
    ROOT,
    SEEDS,
    STUDY,
    load,
    read,
    request,
    run,
    windows,
    write,
)
from route_trials import OUT as PREVIOUS
from route_trials import WORK as ROUTING

OUT = ROOT / "groups"
WORK = ROUTING.parent / "groups"
# Controls have no trained parameters and run just once per window.
REFERENCE = ("fast", "conventional")
PHASES = {
    "profile": ("spatial", "linked"),
    "head": (*REFERENCE, "adaptive", "fixed"),
    "isolated": ("b_only", "spatial", "linked"),
    "gates": ("open", "open_local", "open_root"),
    "selectors": ("counts", "geometric", "rank_swap", "attention1", "attention2"),
}


@lru_cache(maxsize=None)
def original(stage):
    key = load(stage.split("_")[0] + ".json")["overall"]
    return {
        (int(r["seed"]), r["window"]): r
        for r in read(PREVIOUS / (stage + ".csv"))
        if r["arm"] == key
    }


def publish(path, contents):
    # Simultaneous delay trials share the same frozen predictor. A reader
    # hashing that predictor must never see a partially written image.
    if path.exists() and path.read_text() == contents:
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(contents)
    Path(f.name).replace(path)


def policy(phase, arm, seed, w):
    stage = (
        "advance_early" if phase == "profile" else "adaptive" if arm == "adaptive" else "advance"
    )
    row = original(stage)[seed, w]
    manifest = json.loads((STUDY / row["run"] / "complete.json").read_text())
    args = manifest["args"]
    path = Path(args[args.index("--neural-config") + 1])
    for file, digest in manifest["sha256"].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file
    tokens = path.read_text().split()
    assert (
        tokens[0] == "joint1"
        and tokens[4:7] == ["neural", "fixed", "0"]
        and tokens[-1] == "return1"
    )
    route = tokens.index("route1")
    assert tokens[route + 2 : route + 5] == ["0", "1", "0"] and tokens[route + 5] != "off"
    folder = WORK / "configs" / str(seed) / w / arm
    folder.mkdir(parents=True, exist_ok=True)
    # Force outcomes only by moving the designated cutoff outside the range
    # of the integer scores. Both MLPs still reserve their original MAC slots.
    if arm in ("open", "open_root", "spatial", "rules"):
        lines = (STUDY / tokens[3]).read_text().splitlines()
        config = lines[1].split()
        config[5] = str(2**31 - 1 if arm == "spatial" else -(2**31))
        lines[1] = " ".join(config)
        root = folder / "root.txt"
        publish(root, "\n".join(lines) + "\n")
        tokens[3] = str(root.relative_to(STUDY))
    if arm in ("open", "open_local", "rules"):
        tokens[route + 6] = str(-(2**31))
    if arm == "linked":
        tokens[route + 2] = "1"  # Compute the local plan and suppress its packets.
    if arm == "b_only":
        # Remove the A bank, local MLP, local queries and their reservations.
        # The pooled neural root and its completion trigger do not change.
        tokens[1] = tokens[route + 5] = "off"
    if arm in ("attention1", "attention2"):
        # Keep the previous early calibration, including each model's own cost.
        (chosen,) = [
            r
            for r in read(PREVIOUS / "attention/selected.csv")
            if r["family"] == arm and int(r["seed"]) == seed
        ]
        image = PREVIOUS / "attention/models" / f"{arm}_{seed}.txt"
        tokens.extend(
            ["temporal1", str(image.relative_to(STUDY)), chosen["degree"], chosen["cut"], "self"]
        )
    if arm in ("counts", "rules"):
        tokens.append("counts1")
    if arm in ("geometric", "rank_swap", "rules"):
        tokens[6] = "4" if arm == "rank_swap" else "3"
    publish(folder / (arm + ".txt"), " ".join(tokens) + "\n")
    return folder


def matrix(phase):
    for seed in SEEDS[:1] if phase == "profile" else SEEDS:
        for window in windows():
            w = window.split("__")[0] + "__o0" if phase == "profile" else window
            for arm in PHASES[phase]:
                control = arm in REFERENCE
                if control and seed != SEEDS[0]:
                    continue
                yield arm, 0 if control else seed, w


def prepare(phase, arm, seed, w):
    control = arm in REFERENCE
    folder = None if control else policy(phase, arm, seed, w)
    job = request(w, arm, BASE["warmup"], BASE["measure"], folder)
    if not control:
        job["args"] += ["--ml-dest", "L2"]
    job["outcomes"] = "head_wait_and_private"
    job["rob_and_fills"] = phase != "profile"
    if phase in ("gates", "selectors") and (OUT / "compression.csv").is_file():
        job["log_codec"] = "zstd"
    return job


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=PHASES)
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    if args.phase != "profile":
        os.environ["NP_LOG_ROB"] = "1"
    else:
        os.environ.pop("NP_LOG_ROB", None)
    work = list(matrix(args.phase))
    todo = [(seed, prepare(args.phase, arm, seed, w)) for arm, seed, w in work]
    print(args.phase, len(todo), flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(run, j, "groups_" + args.phase, args.summary_only): s for s, j in todo
        }
        rows = []
        for f in as_completed(futures):
            r = f.result()
            r.update(seed=futures[f], placement="L2")
            rows.append(r)
            print(
                len(rows),
                len(work),
                r["window"],
                r["seed"],
                r["arm"],
                round(r["ipc"], 6),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / (args.phase + ".csv"), rows)


if __name__ == "__main__":
    main()
