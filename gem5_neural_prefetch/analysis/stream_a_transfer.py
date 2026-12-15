"""Refit both capacity controls without one algorithm, keeping each early operating point."""

import argparse

from address_data import EARLY, SEEDS
from stream_a_data import OUT, read, save
from stream_a_diagnostics import unpack
from stream_a_fit import run
from stream_a_select import config, export


def transfer(jobs):
    held = sorted({w.split("_")[1] for w in EARLY})
    for name in ("scalar", "compact"):
        ref = read(name)[0]
        a, _ = unpack(ref)
        tasks = [
            (a, s, float(ref["lr"]), [int(ref["epoch"])], fold, "direct")
            for fold in held
            for s in SEEDS
        ]
        rows = run(tasks, jobs, name + "_omit")
        configs = []
        for r in rows:
            file = OUT / "models" / f"{name}_omit_{r['omitted']}_{r['seed']}.txt"
            path = export(r, file)
            configs.append(config(r, path, ref["method"]))
        save(name + "_omit", configs)
        print(name, len(configs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    transfer(p.parse_args().jobs)
