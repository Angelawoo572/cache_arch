"""Extend frozen-priority B inputs with only missing leave-program and control cases."""

import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from plan_io import EARLY, FROZEN, LATER, OUT, RAW, SEEDS, WINDOWS

DEST = OUT.parent / "routing/b"


def dump(name, rows):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with (DEST / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(key):
    file = RAW / ("delta_check_" + key)
    subprocess.run(
        [
            "c++",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-march=native",
            "-std=c++17",
            "-O3",
            f"analysis/discover_{key}.cc",
            "-o",
            file,
        ],
        check=True,
    )


def generate(w):
    early = w in EARLY
    key = "minimum" if early else "replay"
    c = WINDOWS[w]
    cmd = [RAW / ("delta_check_" + key), w, c["period"], c["enable_tick"]]
    d = OUT / "b"
    p = json.loads((d / "policy.json").read_text())
    h = json.loads((d / "encoder.json").read_text())["history"]
    study = w.split("_")[1]
    if early:
        targets = [RAW / w / "edges_minimum.bin"]
        jobs = ""
    else:
        targets = [
            RAW / w / f"{prefix}_qomit_{s}.{ext}"
            for s in SEEDS
            for prefix, ext in (("edges", "bin"), ("work", "bin"), ("pairs", "csv"))
        ]
        cmd.extend([0, FROZEN["gate"]["query_ii"]])
        jobs = "".join(
            f"qomit_{s} {d / f'omit_{study}_{s}.txt'} {h} 0 {p['support']} 32 1\n" for s in SEEDS
        )
    destination = DEST / ("minimum.csv" if early else "qomit.csv")
    if any(t.exists() for t in targets):
        if not destination.exists() or not all(t.exists() for t in targets):
            raise FileExistsError(f"incomplete stream for {w}")
        with destination.open() as f:
            return [row for row in csv.DictReader(f) if row["window"] == w]
    raw = subprocess.check_output(list(map(str, cmd)), input=jobs, text=True)
    print(w, key, flush=True)
    if early:
        names = [
            "window",
            "tag",
            "forecasts",
            "linked",
            "exact",
            "gaps",
            "distinct",
            "overlap",
            "gained",
            "lost",
        ]
        return [next(csv.DictReader(io.StringIO(raw), fieldnames=names))]
    return [{"window": w, **r} for r in csv.DictReader(io.StringIO(raw))]


if __name__ == "__main__":
    with ThreadPoolExecutor(7) as pool:
        list(pool.map(build, ["minimum", "replay"]))
        tasks = {
            w: pool.submit(generate, w) for pair in zip(LATER, EARLY, strict=True) for w in pair
        }
        for wins, name in ((EARLY, "minimum"), (LATER, "qomit")):
            rows = [r for w in wins for r in tasks[w].result()]
            dump(name, rows)
            print(name, len(rows), flush=True)
    print("PASS")
