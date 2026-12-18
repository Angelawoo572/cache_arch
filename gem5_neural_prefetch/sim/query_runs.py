"""Full-window gem5 runs. Extend the frozen MLP path with one query plan per fit.

    python -B sim/query_runs.py train --arms b_only old q_cross --seeds 811 --jobs 8
    python -B sim/query_runs.py test --arms b_only old q_cross --jobs 8
    python -B analysis/query_results.py --arms q_cross
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path

from query_inputs import TRAIN, TEST
from retain_results import recover, TRACES
import retain_runs as prior
from retain_runs import ROOT, SEEDS, installed, length, online, publish, read, setup
from transfer_trials import build as baseline

OUT = ROOT / "measurement/brain/query"
RAW = ROOT / "raw/brain/query"
CONTROLS = ("b_only", "old")


@lru_cache(maxsize=1)
def archive():
    """Reuse the already verified B and temporal MLP runs for earlier inputs."""
    records = {}
    for f in ("live.csv", "transfer_live.csv", "all_models_runs.csv"):
        for row in read(prior.OUT / f):
            if row["arm"] in ("b_only", "mlp"):
                arm = "old" if row["arm"] == "mlp" else "b_only"
                key = (row["name"], arm, int(row["seed"]))
                if key in records:
                    assert records[key]["run"] == row["run"]
                records[key] = row
    return records


@lru_cache(maxsize=None)
def captured(name):
    rows = read(TRACES / name / "baselines.csv")
    assert len(rows) == 2
    return {r["arm"]: dict(r, name=name) for r in rows}


@lru_cache(maxsize=None)
def previous(seed):
    # The descriptor is the one produced by retain_runs.build(n, "mlp", seed).
    # All inputs used an identical file. Leave it and past manifests untouched.
    cfg = prior.RAW / "configs" / str(seed) / "mlp.txt"
    lines = cfg.read_text().splitlines()
    assert lines[0] == installed(seed, "b_only").read_text().strip()
    assert lines[1] == f"rankPath {prior.OUT / 'models' / str(seed) / 'mlp.txt'}"
    assert lines[-1] == "memoField"
    return cfg


def original_binary(job):
    # Controls can run before compilation of the query model. Keep them
    # addressable by their own simulator stamp during the final audit.
    if os.getenv("QUERY_CONTROL_BIN"):
        gem = Path(os.environ["QUERY_CONTROL_BIN"]).resolve()
        del job["inputs"][job["gem5"]]
        st = gem.stat()
        job["gem5"] = str(gem)
        job["inputs"][str(gem)] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    return job


def build(name, arm, seed):
    window = f"micro_{name}__o0"
    if arm == "b_only":
        job = baseline(window, arm, seed)
        job["hold"] = "observe"
        return original_binary(job)

    cfg = previous(seed)
    if arm == "old":
        # Keep the original arm in the manifest and the aligned-load checks.
        # The reporting label "old" distinguishes it from a query MLP.
        return original_binary(prior.build(name, "mlp", seed))

    plan = OUT / "plans" / str(seed) / (arm + ".txt")
    line, = plan.read_text().strip().splitlines()
    extension, field, gate, *_ = line.split()
    assert extension in ("queryA", "queryReuse", "queryBitReuse")
    text = cfg.read_text().rstrip() + "\n" + line + "\n"
    folder = RAW / "configs" / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    publish(folder / (arm + ".txt"), text)
    job = online.request(window, arm, *length(window), folder)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd",
               hold="observe")
    for image in (field, gate):
        file = ROOT / image
        assert job["sha256"][str(file)] == online.digest(file)
    return job


def one(key, summary=False, fresh=False):
    name, arm, seed = key
    if arm == "fast":
        assert seed == 0
        row = recover(captured(name)["fast"])
    elif arm in CONTROLS and not fresh and key in archive():
        row = recover(archive()[key])
    elif arm == "b_only" and seed == SEEDS[0] and not fresh:
        row = recover(captured(name)[arm])
    else:
        job = build(*key)
        row = online.run(job, "query_live", summary)
    assert row["arm"] == ("mlp" if arm == "old" else arm)
    assert row["window"] == f"micro_{name}__o0"
    row.update(name=name, seed=seed, train_input=int(name in TRAIN))
    return row


def options(description, mode=None):
    p = argparse.ArgumentParser(description=description)
    if not mode:
        p.add_argument("mode", choices=("train", "test", "summarize"))
    p.add_argument("--names", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=3 if mode else 8)
    p.add_argument("--prefix", default=None)
    p.add_argument("--fresh-controls", action="store_true",
                   help="Run both controls on the current binary, even if archived")
    args = p.parse_args()
    if mode:
        args.mode = mode
    training = args.mode == "train"
    args.names = list(dict.fromkeys(args.names or (TRAIN if training else TEST)))
    args.arms = list(dict.fromkeys(args.arms))
    args.seeds = list(dict.fromkeys(args.seeds))
    if args.prefix is None:
        args.prefix = "train_" if all(n in TRAIN for n in args.names) else ""
    if "fast" in args.arms:
        p.error("The summary automatically includes the captured Fast control")
    return args


def main():
    opt = options(__doc__)
    setup()
    if opt.mode == "summarize":
        from query_results import summarize
        summarize(opt)
        return
    tasks = [(n, a, s) for s, n, a in product(opt.seeds, opt.names, opt.arms)]
    with ThreadPoolExecutor(opt.jobs) as pool:
        jobs = {pool.submit(one, k, False, opt.fresh_controls): k for k in tasks}
        for i, f in enumerate(as_completed(jobs), 1):
            row = f.result()
            print(i, "/", len(tasks), *jobs[f], int(row["cycles"]), "cycles",
                  {k[14:]: v for k, v in row.items() if k.startswith("learned_query_") and v},
                  flush=True)


if __name__ == "__main__":
    main()
