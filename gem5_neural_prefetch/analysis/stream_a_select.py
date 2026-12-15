"""Choose a streaming TCN using dense early validation and the prior C cap."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from address_data import EARLY, FROZEN, LATER
from distance_encoders import decode
from distance_select import choose
from rebook import submit
from stream_a_data import OUT, WORK, save
from stream_a_fit import groups, model, order


def export(r, where):
    a = model(r)
    where.parent.mkdir(exist_ok=True, parents=True)
    with where.open("w") as f:
        curr = a.idx(False)
        hist = a.idx(True)
        print(
            a.b,
            a.steps,
            a.channels,
            a.hidden,
            int(a.shuffled),
            FROZEN["state"]["slots"],
            FROZEN["gate"]["queue"],
            r["latency"],
            r["seed"],
            len(curr),
            len(hist),
            file=f,
        )
        print(*curr, *hist, file=f)
        for w, b, e in decode(r["image"]):
            print(e, *w.ravel(), *b, file=f)
    return str(where)


def config(r, path, method):
    return dict(
        seed=r["seed"],
        file=str(path),
        **vars(model(r).z),
        cut=r[method],
        latency=r["latency"],
        ii=r["ii"],
        omitted=r["omitted"],
        method=method,
        **{
            k: r[k]
            for k in [
                "steps",
                "channels",
                "hidden",
                "features",
                "lr",
                "epoch",
                "read_mac",
                "update_mac",
                "model_bytes",
                "state_bytes",
                "history_bytes",
                "queue_bytes",
                "target",
            ]
        },
    )


def command(key, r, hold=False):
    return [
        key,
        r["file"],
        *[r[k] for k in ("bins", "width", "step", "depth", "decay")],
        FROZEN["state"]["slots"],
        FROZEN["horizon"],
        r["cut"],
        r["latency"],
        r["ii"],
        FROZEN["gate"]["query_ii"],
        int(hold),
    ]


def replay(work, tag, jobs, dev):
    wins = EARLY if dev else LATER

    def run(w):
        tasks = work(w) if callable(work) else work
        details = {cmd[0]: desc for (cmd, desc) in tasks}
        rows = submit("../plan/a/driver", w, [cmd for cmd, d in tasks], dev)
        print(w, len(rows), flush=True)
        return [dict(**details[r["key"]], **r) for r in rows]

    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for part in pool.map(run, wins) for r in part]
    save(tag, rows)
    return rows


def main(jobs):
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/stream_a_replay.cc",
            "-o",
            WORK / "driver",
        ],
        check=True,
    )
    all_rows = json.loads((WORK / "shortlist.json").read_text())
    scores = groups(all_rows)
    keep = set()
    for attr in ("bank", "steps", "channels", "hidden", "features", "ii"):
        for value in {r[attr] for r in scores}:
            keep.add(max((r for r in scores if r[attr] == value), key=order)["key"])
    work = []
    rows = [r for r in all_rows if r["key"] in keep]
    for r in rows:
        path = export(r, WORK / f"{r['key']}_{r['seed']}.txt")
        for cut in ("cut", "p25", "p37"):
            spec = config(r, path, cut)
            label = {
                "model": "stream",
                "variant": r["key"] + "@" + cut,
                "seed": r["seed"],
                "cut": spec["cut"],
            }
            work.append((command(f"q{len(work)}", spec), label))
    print("early trials", len(work), flush=True)
    results = replay(work, "dense_dev", jobs, True)
    table, winners = choose(results)
    save("choice", table)
    key, method = winners["stream"].split("@")
    rows = [r for r in rows if r["key"] == key]
    (WORK / "direct.json").write_text(json.dumps(rows))
    selected = []
    for r in rows:
        path = export(r, OUT / "models" / f"direct_{r['seed']}.txt")
        selected.append(config(r, path, method))
    save("selected", selected)
    print(selected[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    main(p.parse_args().jobs)
