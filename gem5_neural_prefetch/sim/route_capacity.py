"""Vary output queue capacity without changing the neural compute or issue budget."""

import argparse
import json
import os
from pathlib import Path

from brain_storage import ENGINE, Q, constant
from route_lead import early_reference, run_matrix
from route_trials import BASE, OUT, STUDY, WORK, load, read, request


def policies():
    return {phase: load(phase + ".json")["overall"] for phase in ("advance", "adaptive")}


def choices(phase):
    limit = constant(ENGINE, r"Queue\s*=\s*(\d+)")
    capacities = [limit]
    if phase.endswith("_early"):
        # Reproduce the current depth, double it up to the largest tested depth.
        while capacities[0] > Q:
            capacities.insert(0, capacities[0] // 2)
        assert capacities[0] == Q
    return {
        f"{arm}_q{size}": {"parent": arm, "packets": size}
        for arm in policies().values()
        for size in capacities
    }


def jobs(phase):
    suffix = "_early" if phase.endswith("_early") else ""
    arms = choices(phase)
    for source, parent in policies().items():
        for r in read(OUT / (source + suffix + ".csv")):
            if r["arm"] != parent:
                continue
            manifest = json.loads((STUDY / r["run"] / "complete.json").read_text())
            args = manifest["args"]
            template = Path(args[args.index("--neural-config") + 1])
            text = template.read_text().strip()
            folder = WORK / "capacity" / r["seed"] / r["window"]
            folder.mkdir(parents=True, exist_ok=True)
            for arm, rule in arms.items():
                if rule["parent"] != parent:
                    continue
                config = folder / (arm + ".txt")
                config.write_text(f"{text} packets1 {rule['packets']}\n")
                job = request(r["window"], arm, BASE["warmup"], BASE["measure"], folder)
                job["args"] += ["--ml-dest", "L2"]
                job["outcomes"] = "head_wait_and_private"
                assert job["args"] == [str(config) if x == str(template) else x for x in args]
                assert all(
                    job["sha256"][k] == v
                    for k, v in manifest["sha256"].items()
                    if k != str(template)
                )
                yield int(r["seed"]), job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["capacity_early", "capacity"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--summary-only", action="store_true")
    parser.set_defaults(share_until=None)
    args = parser.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    phase = args.phase
    refs = early_reference() if phase.endswith("_early") else None
    run_matrix(args, phase, choices(phase), list(jobs(phase)), refs)


if __name__ == "__main__":
    main()
