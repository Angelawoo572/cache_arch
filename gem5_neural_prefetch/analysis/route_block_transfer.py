"""Refit the wait head without any graph from one algorithm.

The network recipe and action grid stay fixed. Each fold learns new weights
on the remaining prefixes and calibrates a constant on the remaining suffixes.
The held suffixes measure interval wait under fixed executions, before live IPC.
"""

import argparse
import hashlib
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from brain_results import means
from route_block_data import ACTIONS, EARLY, LENGTHS, REF, RESULT, SEEDS
from route_block_fit import dataset, reward, score
from route_field_model import cost, parse, predict, serialize, train
from route_position_export import CHECK, RECORD
from route_trials import load, write

PROGRAM = np.array([w.split("_")[1] for w in EARLY])


def constant(wait, wi):
    # Match the global selection rule, including first-action tie breaking.
    ratios = [score(wait, wi, np.full(len(wi), j))[0]["ratio"] for j in range(len(ACTIONS))]
    index = int(np.argmin(ratios))
    return index, ratios[index]


def fold(task):
    program, seed, cfg = task
    _, x, keys, labels, wi = dataset(0)
    keep = PROGRAM[wi] != program
    length = LENGTHS.index(cfg["length"])
    target = reward(labels[keep, length], wi[keep], cfg["label"])
    _, net = next(train(x[keep], keys[keep], target, seed, cfg["kind"], cfg["lr"], [cfg["epoch"]]))

    data, x, keys, labels, wi = dataset(1)
    held = PROGRAM[wi] == program
    # Every model is scored on the shortest horizon, even if training used a longer one.
    wait = labels[:, 0]
    fixed, calibration = constant(wait[~held], wi[~held])
    rows = int(held.sum())
    payload = serialize(net)
    model = parse(payload)
    pick = predict(model, x[held], keys[held]).argmax(1)
    metrics, detail = score(wait[held], wi[held], pick)
    ref, _ = score(wait[held], wi[held], np.full(rows, fixed))

    spec = cost(model, k=len(ACTIONS))
    schedule = {k: spec[k] for k in ("macs", "ii", "latency")}
    prefix = ["positions1", len(ACTIONS), REF, *ACTIONS, *schedule.values()]
    path = RESULT / "omit" / f"{program}_{seed}.txt"
    path.write_text(" ".join(map(str, prefix)) + "\n" + payload + "\n")
    records = np.empty(rows, RECORD)
    for field in records.dtype.names:
        records[field] = data[field][held]
    raw = subprocess.check_output([CHECK, path], input=records.tobytes())
    np.testing.assert_array_equal(np.frombuffer(raw, dtype="u1"), ACTIONS[pick])

    lead = int(ACTIONS[fixed])
    audit = dict(
        program=program,
        seed=seed,
        rows=rows,
        **schedule,
        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        mismatches=0,
        path=str(path.relative_to(RESULT)),
        train_rows=int(keep.sum()),
        calibration_rows=int((~held).sum()),
        fixed=lead,
        calibration_ratio=calibration,
    )
    report = {
        "program": program,
        "seed": seed,
        "fixed": lead,
        "windows": len(detail),
        "rows": rows,
        "ratio": metrics["ratio"],
        "fixed_ratio": ref["ratio"],
        "vs_fixed": metrics["ratio"] / ref["ratio"],
        "worst": metrics["worst"],
        "wins": metrics["wins"],
        "mean_lead": metrics["mean_lead"],
    }
    print(program, seed, rows, lead, metrics["ratio"], flush=True)
    return audit, report


def main(jobs):
    choice = load("blocks/choice.json")
    assert choice["actions"] == ACTIONS.tolist()
    (RESULT / "omit").mkdir(exist_ok=True)
    tasks = product(sorted(set(PROGRAM.tolist())), SEEDS, [choice["model"]])
    with ProcessPoolExecutor(jobs) as pool:
        checks, reports = zip(*pool.map(fold, tasks), strict=True)
    write(RESULT / "omit_check.csv", checks)
    write(RESULT / "omit_by_seed.csv", reports)
    measures = [k for k in reports[0] if k not in ("program", "seed", "fixed")]
    write(RESULT / "omit.csv", list(means(reports, ["program", "fixed"], measures)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    main(cli.parse_args().jobs)
