"""Export the early winner once, separately from all retraining and ablation outputs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from frozen_indicator import SOURCE, SOURCES, digest, inputs, reserve
from indicator_data import read, windows
from indicator_train import NAMES, later
from neural_data import CFG, FEATURES, OUT, WORK
from neural_issuer import INTERVAL, QUEUE, WIDTH

DATA = OUT / "flat"


def record(row, params, temp, reference):
    win = row["window"]
    folder = temp / win
    folder.mkdir()
    scores = WORK / "flat" / win / (params["name"] + "_" + str(params["seed"]) + ".u8")
    counts = reserve(WORK / "frozen_schedule", params, row, scores, folder)
    if later(win):
        for k, v in counts.items():
            if v != int(reference[win][k]):
                raise ValueError(f"Original replay differs at {win}/{k}")
    print(win, counts["accepted"], flush=True)
    return {
        "window": win,
        "period": int(row["period"]),
        "enable_tick": int(row["enable_tick"]),
        "input_sha256": {k: digest(path) for k, path in inputs(win).items()},
        "output_sha256": {
            "scores.u8": digest(scores),
            "gate.u8": digest(folder / "gate.u8"),
            "slots.bin": digest(folder / "slots.bin"),
        },
        "counts": counts,
    }


def parameters():
    # The historical reference seed predates all model selection. Never rank seeds.
    seed = CFG["seed"]
    (name,) = [r["name"] for r in read(DATA / "selection.csv") if r["selected"] == "1"]
    spec = json.loads((DATA / "settings.json").read_text())[name]
    (cut,) = [
        r
        for r in read(DATA / "thresholds.csv")
        if r["gate"] == name and int(r["seed"]) == seed and r["policy"] == "and"
    ]
    (cost,) = [r for r in read(DATA / "cost.csv") if r["name"] == name and int(r["seed"]) == seed]
    _, slots, shift, delay, fifo = next(v for v in CFG["updates"] if v[0] == spec["tag"])
    model = DATA / "models" / f"{name}_{seed}.txt"
    params = {
        "name": name,
        "arch": spec["arch"],
        "seed": seed,
        "shape": [int(cost["query_inputs"]), spec["hidden"], int(cost["heads"])],
        "scalar_inputs": ["C", "P", "F"] + [NAMES[k] for k in FEATURES[spec["inputs"]]],
        "history": spec["history"],
        "step_fields": ["valid", "gap", "late", "stride", "spp", "interval", "service", "delta"]
        if spec["history"]
        else [],
        "targets": spec["label"].split("+"),
        "horizon": CFG["horizon"],
        "weight_bits": spec["bits"],
        "lanes": CFG["mac_lanes"],
        "state": {"slots": slots, "shift": shift, "delay": delay, "fifo": fifo},
        "gate": {
            "utility": int(cut["utility_cutoff"]),
            "risk": int(cut["risk_cutoff"]),
            "decision": int(cost["cycles_32"]),
            "query_ii": int(cost["ii_32"]),
            "widths": [1, 1, WIDTH],
            "launch_ii": INTERVAL,
            "queue": QUEUE,
        },
        "weights_sha256": digest(model),
        "source_sha256": {k: digest(SOURCE / k) for k in SOURCES},
    }
    return params, model


def export(path, jobs):
    params, model = parameters()
    name, seed = params["name"], params["seed"]
    reference = {
        r["window"]: r
        for r in read(DATA / "windows.csv")
        if r["gate"] == name
        and int(r["seed"]) == seed
        and r["timing"] == "hardware"
        and r["choice"] == "packed"
        and r["service"] == "-1"
    }
    if path.exists():
        raise FileExistsError(f"Choose a new export directory: {path}")
    with TemporaryDirectory(dir=WORK) as temp, ThreadPoolExecutor(jobs) as pool:
        params["windows"] = list(
            pool.map(
                partial(record, params=params, temp=Path(temp), reference=reference), windows()
            )
        )
    path.mkdir()
    copyfile(model, path / "weights.txt")
    manifest = path / "indicator.json"
    manifest.write_text(json.dumps(params, indent=2) + "\n")
    (path / "indicator.sha256").write_text(digest(manifest) + "  indicator.json\n")
    print("Exported", name, seed, path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--output", default=WORK / "candidate", type=Path)
    args = p.parse_args()
    export(args.output, args.jobs)
