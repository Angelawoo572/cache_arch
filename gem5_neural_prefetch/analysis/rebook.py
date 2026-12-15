"""Rebook delayed proposals without changing the gate, Fast traffic or issue limits."""

import argparse
import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from address_data import DATA, EARLY, FROZEN, LATER, ROOT, SEEDS, WINDOWS, boundary
from address_data import OUT as PRIOR
from address_history import NAMES, SCALE, read_history
from address_model import Spec, cost
from address_runtime import build, choose, ranked
from indicator_data import arrays

OUT = ROOT / "measurement/feedback"
WORK = ROOT / "raw/feedback"
G = FROZEN["gate"]


def write(key, rows):
    rows = list(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (key + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compile_unit(name):
    WORK.mkdir(exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            "sim/np_ext",
            "analysis/" + name + ".cc",
            "-o",
            WORK / name,
        ],
        check=True,
    )


def args(w, dev=False, retry=False):
    p = WINDOWS[w]["period"]
    tick = WINDOWS[w]["enable_tick"]
    base = tick // p // 16 * 16
    last = int(arrays(w)["tick"][-1]) // p - base
    lo = (boundary(w) + p - 1) // p - base if dev else 0
    hi = last - FROZEN["horizon"] if dev else 2**32 - 1
    return [
        w,
        p,
        tick,
        last,
        G["decision"],
        G["widths"][2],
        G["launch_ii"],
        G["queue"],
        lo,
        hi,
        int(retry),
    ]


def submit(unit, w, tasks, dev=False, retry=False):
    text = "".join(" ".join(map(str, row)) + "\n" for row in tasks)
    out = subprocess.run(
        [str(WORK / unit), *map(str, args(w, dev, retry))],
        input=text,
        capture_output=True,
        check=False,
        text=True,
    )
    if out.returncode:
        raise RuntimeError(f"{unit} {w} {out.returncode}: " + out.stderr[-1000:])
    return [dict(window=w, **r) for r in csv.DictReader(io.StringIO(out.stdout))]


def generate(w):
    d = WORK / w
    meta, x, _ = read_history(w)
    ref = json.loads((PRIOR / "predictor.json").read_text())
    pol = ref["decision"]["neural"]
    ready = np.ones(len(x), bool)
    for seed in SEEDS:
        m = json.loads((PRIOR / "models" / f"offset_{seed}.json").read_text())
        c = [NAMES.index(k) for k in m["names"]]
        q = ranked(x[:, c] / SCALE[c], m, pol["k"], True)
        for suffix, allow in [
            ("mlp", ready),
            ("tree", np.fromfile(d / "tree.u8", "u1")),
            ("third", np.fromfile(d / f"third_{seed}.u8", "u1")),
        ]:
            delta = choose(meta["line"], q, allow, pol["depth"])
            if suffix == "mlp" and w in LATER:
                assert np.array_equal(delta, np.fromfile(DATA / w / f"neural_{seed}.i8", "i1"))
            delta.tofile(d / f"{suffix}{seed}.i8")
    supplied = np.broadcast_to(np.asarray(ref["model"]["delta"], "i1"), q.shape)
    choose(meta["line"], supplied, ready, pol["depth"]).tofile(d / "global.i8")
    choose(meta["line"], supplied, np.fromfile(d / "tree.u8", "u1"), pol["depth"]).tofile(
        d / "global_tree.i8"
    )


def jobs():
    ref = json.loads((PRIOR / "predictor.json").read_text())
    s = Spec(**ref["model"]["spec"])
    file = f"mlp{FROZEN['seed']}.i8"
    for delay in [*range(17), 32]:
        for mode, m in [("fifo", 0), ("deadline", 1), ("shift", 2)]:
            yield [f"{mode}_{delay}", file, delay, 0, 0, m, 0, 0, 0]
    for lanes in (8, 16, 32):
        c = cost(s, lanes)
        latency = c["latency"] + ref["decision"]["neural"]["extra"]
        for mode, t, share in [
            ("parallel", max(0, latency - G["decision"]), 0),
            ("serial", latency, 0),
            ("shared", latency, G["query_ii"]),
        ]:
            yield [f"{mode}_{lanes}", file, t, c["ii"], share, 0, 1, 0, 0]
    for name in ("none", "global", "global_tree"):
        yield [name, name if name == "none" else name + ".i8", 0, 0, 0, 0, 1, 0, 0]
    for seed in SEEDS:
        for model in ("mlp", "third", "tree"):
            for key, busy in [("serial", 0), ("shared", G["query_ii"])]:
                yield [
                    f"{key}_{model}_{seed}",
                    f"{model}{seed}.i8",
                    ref["cost"]["latency"] + ref["decision"]["neural"]["extra"],
                    ref["cost"]["ii"],
                    busy,
                    0,
                    1,
                    0,
                    0,
                ]


def run(w):
    generate(w)
    if w in EARLY:
        return [], []
    work = list(jobs())
    a = submit("rebook", w, work)
    b = submit(
        "rebook",
        w,
        [
            t
            for t in work
            if t[0] in ["global", "none", "fifo_0", "fifo_6", "fifo_16", "serial_32", "shared_32"]
        ],
        retry=True,
    )
    print(w, flush=True)
    return a, b


def main(n):
    build()
    compile_unit("rebook")
    with ThreadPoolExecutor(n) as pool:
        batches = list(pool.map(run, LATER + EARLY))
    for i, file in enumerate(["rebook", "retry_pf"]):
        write(file, [r for batch in batches for r in batch[i]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    main(p.parse_args().jobs)
