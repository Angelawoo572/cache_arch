"""Change gate computation, fanout and producer discovery one at a time."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from statistics import geometric_mean

from batch_slots import capacity
from dual_data import EARLY, LATER, SEEDS
from group_trials import BASE, PREVIOUS, STUDY, WORK, policy, read, request, run, write
from group_trials import OUT as GROUPS
from list_trials import freeze

RAW = WORK.parent / "producer"
OUT = GROUPS.parent / "producer"
ARMS = {
    "replay": {},
    "no_gate": {"bypass": [1, 1]},
    "no_local_gate": {"bypass": [1, 0]},
    "no_root_gate": {"bypass": [0, 1]},
    "quick_rules": {"bypass": [1, 1], "counts": True},
    "single": {"list": [1, 1]},
    "store4": {"list": [4, 2]},
    "three": {"list": [4, 3]},
    "four": {"list": [4, 4]},
    "h2": {"heads": 2},
    "h4": {"heads": 4},
    "both_heads": {"heads": 2, "local": "attention2"},
}


def keys(phase):
    # The later comparison isolates latency-free gate bypass plus cheap
    # selectors. Both the replay and the deterministic rule run once.
    arms = ARMS if phase == "early" else ("replay", "quick_rules")
    for w in EARLY if phase == "early" else LATER:
        for arm in arms:
            yield arm, SEEDS[0], w


def build(phase, arm, s, w):
    spec = ARMS[arm]
    parent = spec.get("local", "fixed")
    folder = policy("profile" if phase == "early" else "head", parent, s, w)
    tokens = (folder / (parent + ".txt")).read_text().split()
    i = tokens.index("list1")
    assert tokens[i + 1 : i + 3] == ["2", "2"] and tokens[6] == "0"
    if "list" in spec:
        tokens[i + 1 : i + 3] = map(str, spec["list"])
    if "bypass" in spec:
        assert tokens[-1] == "return1"
        tokens += ["bypass1", *map(str, spec["bypass"])]
        if spec.get("counts"):
            tokens[6] = "1"
            tokens.append("quick_counts1")
    if h := spec.get("heads"):
        path = OUT / "models" / f"h{h}_{s}.txt"
        (stamp,) = [
            r
            for r in read(OUT / "early_images.csv")
            if int(r["heads"]) == h and int(r["seed"]) == s
        ]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == stamp["sha256"]
        before = (STUDY / tokens[2]).read_text().splitlines()[0].split()
        after = path.read_text().splitlines()[0].split()
        assert after[0] == "typedmulti1" and after[-1] == str(h)
        assert before[1] == after[1] and before[4:8] == after[4:8], (before, after)
        tokens[2] = str(path.relative_to(STUDY))
    dest = RAW / "configs" / str(s) / w
    dest.mkdir(exist_ok=True, parents=True)
    (dest / (arm + ".txt")).write_text(" ".join(tokens) + "\n")
    job = request(w, arm, BASE["warmup"], BASE["measure"], dest)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd")
    return job


def calibrate(rows):
    parent = {r["window"]: r for r in rows if r["arm"] == "replay"}
    old = {
        r["window"]: r
        for r in read(PREVIOUS / "advance_early.csv")
        if r["arm"] == json.loads((PREVIOUS / "advance.json").read_text())["overall"]
        and int(r["seed"]) == SEEDS[0]
    }
    for w, r in parent.items():
        for k in ("online_ticks", "dram_bytes", "load_wait_ticks", "issued_btu", "used_btu"):
            assert int(r[k]) == int(old[w][k]), (w, k)
    rank = []
    for arm in ARMS:
        pairs = [(r, parent[r["window"]]) for r in rows if r["arm"] == arm]
        assert len(pairs) == len(EARLY)
        gains = [x["ipc"] / p["ipc"] for x, p in pairs]
        dram = [x["dram_bytes_per_ki"] / p["dram_bytes_per_ki"] for x, p in pairs]
        rank.append(
            {
                "arm": arm,
                "windows": len(pairs),
                "wins": sum(g > 1 for g in gains),
                "ipc": 100 * (geometric_mean(gains) - 1),
                "worst": 100 * (min(gains) - 1),
                "dram": 100 * (geometric_mean(dram) - 1),
            }
        )
    rank.sort(key=lambda r: (-r["ipc"], -r["worst"], r["dram"]))
    write(OUT / "early_rank.csv", rank)
    freeze(OUT / "choice.json", {"winner": rank[0]["arm"], "arms": ARMS})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["early", "later"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    o = p.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    if o.phase == "later" and not o.prepare_only:
        assert json.loads((OUT / "choice.json").read_text())["arms"] == ARMS
    todo = []
    for arm, s, w in keys(o.phase):
        if o.summary_only:
            folder = STUDY / "raw/online" / ("producer_" + o.phase) / (w + "__" + arm)
            (path,) = folder.glob("*/complete.json")
            job = json.loads(path.read_text())
            assert job["window"] == w and job["arm"] == arm
            config = job["args"][job["args"].index("--neural-config") + 1]
            assert config == str(RAW / "configs" / str(s) / w / (arm + ".txt"))
        else:
            job = build(o.phase, arm, s, w)
        todo.append((s, job))
    print(o.phase, len(todo), flush=True)
    if o.prepare_only:
        return
    rows = []
    with ThreadPoolExecutor(o.jobs) as pool:
        fs = {}
        pending = iter(todo)
        while len(rows) < len(todo):
            cap = o.jobs if o.summary_only else capacity(len(fs), o.jobs)
            while len(fs) < cap:
                item = next(pending, None)
                if item is None:
                    break
                s, j = item
                fs[pool.submit(run, j, "producer_" + o.phase, o.summary_only)] = s
            if not fs:
                time.sleep(30)
                continue
            done = wait(fs, timeout=60, return_when=FIRST_COMPLETED).done
            if not done:
                continue
            f = next(iter(done))
            row = f.result()
            row.update(seed=fs.pop(f), placement="L2")
            rows.append(row)
            print(
                len(rows),
                len(todo),
                row["window"],
                row["seed"],
                row["arm"],
                round(row["ipc"], 6),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / (o.phase + "_runs.csv"), rows)
    if o.phase == "early":
        calibrate(rows)


if __name__ == "__main__":
    main()
