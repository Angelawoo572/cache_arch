"""Whole programs, fixed models. No access labels or per-program tuning."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from batch_slots import paced
from group_trials import SEEDS, policy, publish, read
from online_runs import digest, request, run, windows, write
from transfer_inputs import ADDED, MICRO, OUT, RAW, ROOT, length

# Reuse the complete audited graph runs for Fast and the calibrated network.
FULL = "root_broad"
LOCAL = ("a_only", "b_only")
DETERMINISTIC = ("fast",)
MODELS = (FULL, *LOCAL)
TARGETS = [f"micro_{k}__o0" for k in MICRO] + [f"{k}__o0" for k in ADDED]
GRAPH = list(windows())
TAG = "whole_windows"


@lru_cache(maxsize=None)
def template(seed, arm):
    # Compare the actual descriptors on all eight parent windows. Only
    # filenames can differ. No new workload is used to construct the policy.
    frozen = None
    for w in GRAPH:
        cfg = policy("head", arm, seed, w) / (arm + ".txt")
        fields = cfg.read_text().split()
        norm = tuple(
            digest(ROOT / token) if (ROOT / token).is_file() else token for token in fields
        )
        if frozen is None:
            frozen = norm
        assert norm == frozen
    return tuple(fields)


def signature(path):
    return tuple(
        digest(ROOT / part) if (ROOT / part).is_file() else part
        for part in path.read_text().split()
    )


def installed(seed, arm):
    return RAW / "frozen" / str(seed) / (arm + ".txt")


def install_from_template(seed, tokens):
    """Apply the calibrated root cutoff and emit the three transfer policies."""
    # Resolve the broad end of the grant-price curve on the early reservoirs.
    # The smaller grant cost gives recall priority when the scores are tied.
    prior = OUT.parent / "dual"
    price = json.loads((prior / "root_prices.json").read_text())["broad"]
    curve = [r for r in read(prior / "root_screen.csv") if int(r["seed"]) == seed]
    (selected,) = [r for r in curve if float(r["price"]) == price]
    assert int(selected["targets"]) == max(int(r["targets"]) for r in curve)
    fields = list(tokens)
    assert fields[4:7] == ["neural", "fixed", "0"] and fields[-1] == "return1"
    # The local-only intervention never reads the root score. Preserve the
    # earlier A-only descriptor byte for byte so its audited results can be reused.
    local = fields.copy()
    local[2] = "off"
    local.remove("return1")
    root = (ROOT / fields[3]).read_text().splitlines()
    settings = root[1].split()
    assert int(selected["cut"]) <= int(settings[5])
    settings[5] = selected["cut"]
    root[1] = " ".join(settings)
    folder = installed(seed, FULL).parent
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "pooled.txt"
    publish(path, "\n".join(root) + "\n")
    fields[3] = str(path.relative_to(ROOT))
    linked = fields.copy()
    linked[1] = linked[linked.index("route1") + 5] = "off"
    for a, line in [(FULL, fields), ("b_only", linked), ("a_only", local)]:
        publish(installed(seed, a), " ".join(line) + "\n")


def install(seed):
    install_from_template(seed, template(seed, "fixed"))
    prior = OUT.parent / "dual"
    # Check all archived full executions. File paths can differ across windows,
    # but each threshold, timing setting, model image and switch must match.
    expected = signature(installed(seed, FULL))
    matches = set()
    for r in read(prior / "later.csv"):
        if r["arm"] != FULL or int(r["seed"]) != seed:
            continue
        job = json.loads((ROOT / r["run"] / "complete.json").read_text())
        args = job["args"]
        cfg = Path(args[args.index("--neural-config") + 1])
        assert all(digest(Path(f)) == h for f, h in job["sha256"].items())
        assert signature(cfg) == expected
        matches.add(r["window"])
    assert matches == set(GRAPH)


def descriptor_rows():
    for s in SEEDS:
        for a in MODELS:
            path = installed(s, a)
            parts = path.read_text().split()
            yield {
                "arm": a,
                "seed": s,
                "sha256": digest(path),
                "images": " ".join(digest(ROOT / t) for t in parts if (ROOT / t).is_file()),
            }


def verify_design():
    expected = read(OUT / "descriptors.csv")
    actual = [{k: str(v) for k, v in r.items()} for r in descriptor_rows()]
    assert expected == actual, "A descriptor or neural weight differs from the audited policy"


def keys():
    for s in SEEDS:
        for w in TARGETS:
            if s == SEEDS[0]:
                for a in DETERMINISTIC:
                    yield w, a, 0
            for a in MODELS:
                yield w, a, s
        for w in GRAPH:
            for a in LOCAL:
                yield w, a, s


def build(w, arm, seed):
    fixed = arm in DETERMINISTIC
    directory = None if fixed else RAW / "frozen" / str(seed)
    job = request(w, arm, *length(w), directory)
    if not fixed:
        job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    return job


def one(key, summary):
    w, arm, seed = key
    row = run(build(w, arm, seed), TAG, summary)
    row.update(seed=seed, placement="L2")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--expand", nargs=2, action="append", default=[], metavar=("DONE_FILE", "JOBS"))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--pilot", action="store_true")
    o = p.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    todo = list(keys())
    assert len(todo) == len(set(todo))
    if o.pilot:
        todo = [k for k in todo if k[0] == "micro_stride__o0" and k[2] in (0, SEEDS[0])]
    if o.prepare_only:
        for s in SEEDS:
            install(s)
        write(OUT / "descriptors.csv", list(descriptor_rows()))
    verify_design()
    print(len(todo), "runs", flush=True)
    if o.prepare_only:
        return
    rows = []
    limits = [(Path(f), int(n)) for f, n in o.expand]
    assert len(limits) <= 1
    with ThreadPoolExecutor(max([o.jobs] + [n for _, n in limits])) as pool:
        jobs = [(key, o.summary_only) for key in todo]
        for _, r in paced(pool, one, jobs, o.jobs, expand=limits[0] if limits else None):
            rows.append(r)
            print(
                len(rows),
                len(todo),
                r["window"],
                r["seed"],
                r["arm"],
                round(r["ipc"], 7),
                flush=True,
            )
    rows.sort(key=lambda r: (r["window"], r["arm"], r["seed"]))
    write(OUT / ("pilot.csv" if o.pilot else "runs.csv"), rows)


if __name__ == "__main__":
    main()
