"""Dense early selection using the frozen issuer with delayed requests rebooked."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from address_data import EARLY, LATER
from distance_select import choose
from lead_a_data import OUT, WORK, save
from rebook import submit
from stream_a_select import command, config, export


def replay(specs, tag, jobs, dev):
    wins = EARLY if dev else LATER

    def run(part):
        w, start, chunk = part
        commands = []
        lookup = {}
        for index, (spec, desc) in enumerate(chunk, start):
            if spec["omitted"] not in ("none", w.split("_")[1]):
                continue
            key = f"l{index}"
            commands.append(command(key, spec))
            lookup[key] = dict(**desc, seed=spec["seed"], cut=spec["cut"], omitted=spec["omitted"])
        if not commands:
            return []
        rows = submit("../routing/a/driver", w, commands, dev)
        assert len(rows) == len(commands)
        print(w, len(rows), flush=True)
        return [dict(**lookup[r["key"]], **r) for r in rows]

    # Interleave long and short windows. Every replay starts from a cold table.
    chunks = [
        (w, start, specs[start : start + 24]) for start in range(0, len(specs), 24) for w in wins
    ]
    with ThreadPoolExecutor(jobs) as pool:
        result = [r for part in pool.map(run, chunks) for r in part]
    save(tag, result)
    return result


def publish(rows, name, policy):
    specs = []
    for r in rows:
        path = OUT / "models" / f"{name}_{r['omitted']}_{r['seed']}.txt"
        export(r, path)
        specs.append(config(r, path, policy))
    save(name, specs)
    return specs


def choose_model(jobs):
    rows = json.loads((WORK / "finalists.json").read_text())
    trials = []
    for r in rows:
        path = export(r, WORK / f"{r['key']}_{r['seed']}.txt")
        for method in ("cut", "p10", "p25"):
            trials.append(
                (config(r, path, method), {"model": "lead", "variant": r["key"] + "@" + method})
            )
    print("trials", len(trials), flush=True)
    dense = replay(trials, "early", jobs, True)
    table, winners = choose(dense)
    save("choice", table)
    key, method = winners["lead"].split("@")
    best = [r for r in rows if r["key"] == key]
    (WORK / "winner.json").write_text(json.dumps(best))
    print(publish(best, "selected", method)[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    choose_model(p.parse_args().jobs)
