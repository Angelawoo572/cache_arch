#!/usr/bin/env python3
"""Process published M9 captures incrementally. No writes to a run or checkpoint.

Run after sourcing sim/env.sh. `watch` waits for the specified matrix, `ready`
scores only complete groups, `export` publishes verified CSVs. A single writer
owns the analysis lock. It may overlap traversal_matrix runs: launch_one renames only
after close and validation. A failed group never publishes a partial score.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import traversal_matrix as m

ROOT = m.RUNS.parent
RESULTS = ROOT / "scored"
ANCHOR = m.arm("all")


def batches():
    """Each newly simulated arm is validated once except reused B2 controls."""
    for kind in ("pair", "anchor", "sweep"):
        for w in m.windows("sweep"):
            groups = dict(m.groups("sweep" if kind == "sweep" else "anchor"))
            for budget, names in groups.items():
                if kind == "pair":
                    names = names[:2]
                elif budget == 2:
                    exclude = set(dict(m.groups("anchor"))[2][1:]) if kind == "sweep" else {ANCHOR}
                    names = [x for x in names if x not in exclude]
                jobs = [j for j in m.jobs("sweep", [w], budget) if j.name in names]
                yield f"{w.key}__{kind}_b{budget}", w, jobs


def build_key(jobs):
    records = [m.read(j.path / "m9_provenance.json") for j in jobs]
    m.require(records and all(r == records[0] for r in records), jobs[0].path)
    return records[0]


def ready(jobs):
    return all((j.path / "m9_provenance.json").is_file() for j in jobs)


def csv_rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if not keys:
        return
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(tag, w, jobs):
    dest = RESULTS / tag
    expected = build_key(jobs)
    if dest.exists():
        m.require(m.read(dest / "verified.json")["inputs"] == expected, tag)
        return
    stage = Path(tempfile.mkdtemp(prefix=tag + ".", dir=ROOT))
    print("start", tag, stage.name, flush=True)
    m.resources(4)
    with (stage / "analysis.log").open("x") as log:
        def run(*args):
            subprocess.run(["nice", "-n", "19", sys.executable, "-u", *map(str, args)],
                           cwd=m.STUDY, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Use an isolated child for validation and the high-memory score.
        run(Path(__file__).resolve(), "child", "--tag", tag, "--out", stage / "tables")
        folder = stage / "tables"
        if "__pair_" in tag:
            for script, target in (("traversal_lifecycle", "lifecycle"), ("traversal_context", "context")):
                run("analysis/" + script + ".py", "--runs", m.RUNS, "--window", w.key,
                    "--arm", ANCHOR, "--out", folder / (target + ".csv"))
        run("analysis/traversal_rollup.py", folder, "--out", stage / "audit")
    log = (stage / "analysis.log").read_text()
    checks = {name: log.count(name + " PASS") for name in
              ("V1", "V2", "V4", "V5", "V4 and V5 S7 and S10")}
    n = sum(j.capture for j in jobs)
    m.require(list(checks.values()) == [1, len(jobs) - n, n, n, n], (tag, checks))
    rows = list(csv_rows(folder / "windows.csv"))
    m.require({r["arm"] for r in rows} == set(w.conventional) | {j.name for j in jobs}, tag)
    tables = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.csv")}
    metadata = dict(inputs=expected, checks=checks, tables=tables)
    (stage / "verified.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stage.rename(dest)
    print("verified", tag, flush=True)


def child(tag, out):
    _, w, jobs = next(x for x in batches() if x[0] == tag)
    m.validate(jobs, [w])
    names = [j.name for j in jobs if j.capture]
    m.require(names[0].startswith("m9_fast_"), names)
    m.analysis("traversal_score.py", "--fast", names[0], "--runs", m.RUNS,
               "--arms", ",".join([*w.conventional[1:], *names[1:]]),
               "--only", w.key, "--out", out)


def collect(items, dest, partial):
    """Consolidate unique window, arm, reference tuples. Refuse mixed builds."""
    groups = [(tag, w, js) for tag, w, js in items if (RESULTS / tag).is_dir()]
    m.require(groups and (partial or len(groups) == len(items)), "incomplete requested matrix")
    windows, inputs, ledger, seen = {}, {}, [], set()
    tables = {k: [] for k in ("windows", "sites", "mechanisms", "relations", "context", "lifecycle")}
    for tag, w, js in groups:
        path = RESULTS / tag
        info = m.read(path / "verified.json")
        data = info["inputs"]
        m.require(data == build_key(js) and data["window"] == w.key, tag)
        m.require(inputs.setdefault(w.key, data) == data, tag)
        seen.update(j.path.name for j in js)
        ledger.append(dict(group=tag, **data, **info["checks"]))
        existing = set(windows)
        for name, target in tables.items():
            p = path / "tables" / (name + ".csv")
            if p.name not in info["tables"]:
                continue
            m.require(hashlib.sha256(p.read_bytes()).hexdigest() == info["tables"][p.name], p)
            for row in csv_rows(p):
                if name not in ("context", "lifecycle"):
                    key = (w.key, row["arm"], row["reference"])
                    if name == "windows":
                        values = {k: v for k, v in row.items() if v}
                        m.require(windows.setdefault(key, values) == values, key)
                    if key in existing:
                        continue
                target.append(row)
    m.require(len({r["simulator"] for r in inputs.values()}) == 1, "mixed simulators")
    if len(groups) == len(items):
        m.require(seen == {j.path.name for _, _, jobs in items for j in jobs}, "missing job")
    dest.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        write(dest / (name + ".csv"), rows)
    write(dest / "validation.csv", ledger)
    print(len(groups), "verified groups,", len(seen), "distinct new jobs")
    m.analysis("traversal_rollup.py", dest, "--out", dest / "report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("watch", "ready", "child", "export"))
    parser.add_argument("--tag")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--through", choices=("pair", "anchor", "sweep"), default="sweep")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.action == "child":
        child(args.tag, args.out)
        return
    m.require(m.STUDY == Path(os.environ["GEM5_STUDY"]).resolve(), "source sim/env.sh")
    items = list(batches())
    if args.through != "sweep":
        items = [x for x in items if "__sweep_" not in x[0]]
    if args.through == "pair":
        items = [x for x in items if "__pair_" in x[0]]
    if args.action == "export":
        m.require(args.out, "specify a new --out folder")
        collect(items, args.out, args.partial)
        return
    RESULTS.mkdir(exist_ok=True)
    with (ROOT / "analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = set()
        while True:
            pending = [x for x in items if not (RESULTS / x[0]).exists() and x[0] not in failures]
            complete = [x for x in pending if ready(x[2])]
            if not pending or (args.action == "ready" and not complete):
                break
            if not complete:
                time.sleep(90)
                continue
            workers = min(args.workers, len(complete))
            while workers:
                try:
                    m.resources(4 * workers)
                    break
                except ValueError:
                    workers -= 1
            if not workers:
                if args.action == "ready":
                    raise ValueError("insufficient analysis headroom")
                time.sleep(90)
                continue
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(score, *x): x[0] for x in complete}
                for t in as_completed(tasks):
                    try:
                        t.result()
                    except Exception as err:
                        print("FAILED", tasks[t], repr(err), flush=True)
                        failures.add(tasks[t])
        m.require(not failures, f"unverified groups: {sorted(failures)}")


if __name__ == "__main__":
    main()
